// SPDX-License-Identifier: GPL-3.0-or-later
//
// v2mesh -- Copyright (C) 2026  Qianqian Fang <q.fang at neu.edu>
//
// v2mesh.cpp -- command-line driver: multi-label volume -> sizing field ->
// graded hex particles -> truss relaxation -> tessellation (stages added
// incrementally; see the plan in README.md).

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "v2m_inflate.h"
#include "v2m_jmesh.h"
#include "v2m_mesh.h"
#include "v2m_meshio.h"
#include "v2m_modes.h"
#include "v2m_remesh.h"
#include "v2m_cdt.h"
#include "v2m_log.h"
#include "v2m_2d.h"
#include "v2m_pipeline.h"
#include "v2m_tpm.h"
#include "v2m_shapes.h"
#include "v2m_volume.h"
#include "jdai_opt.h"

namespace {

// the surfaces of a surface file, or of a tet mesh (its region surfaces)
tn::Mesh read_surfaces(const std::string& path) {
    tn::Mesh m = tn::read_mesh(path);

    if (m.tris.empty() && !m.tets.empty()) {
        tn::add_faces(m);
        m.tets.clear();
        m.tet_labels.clear();
        tn::compact_nodes(m);   // (the interior nodes dropped)
    }

    return m;
}

struct Config {
    std::string input, shape, output;
    std::string mode = "mesh";        // --mode: mesh (default) surface points check
    bool faces = false;               // --faces: also write the region surfaces (MeshSurf)
    int opt_rounds = 3;               // --opt-rounds (--mode optimize)
    std::string inflate;              // --inflate L1+L2..[,..]: inflate those label sets' boundaries
    std::string inflate_out;          // --inflate-out: the inflated mesh (default <output>_inflated.<ext>)
    tn::InflateParams infl;           // --inflate-iters, --inflate-dist, --inflate-substep
    std::string image;                // --image: the volume beside a point / mesh input
    double raster_voxel = 0;          // --raster-voxel (--mode remesh / repair, shapes); 0 = automatic
    bool shape_clip = true;           // --shape-clip: shapes cut to the first object
    bool exact_tess = false;          // --exact-tess: surface / repair with the full tessellation
    double cdt_fill = -1;             // --cdt-fill (--mode cdt): interior point spacing; 0 none, < 0 automatic
    double step_tol = 0, step_angle = 15;   // --step-tol, --step-angle: a STEP file's tessellation
    int dim = 96;
    tn::PipelineOptions o;
    tn::TpmOptions tpm;
    std::vector<std::string> given;   // the flags set on the command line (2-D mode keeps its own defaults)
};

std::vector<int> int_list(const std::string& v) {
    std::vector<int> r;
    size_t p0 = 0;

    while (p0 <= v.size()) {
        const size_t p1 = v.find(',', p0);
        r.push_back(std::atoi(v.substr(p0, p1 == std::string::npos ? std::string::npos : p1 - p0).c_str()));

        if (p1 == std::string::npos) {
            break;
        }

        p0 = p1 + 1;
    }

    return r;
}

void usage(const char* exe) {
    std::fprintf(stderr,
                 "v2mesh " V2M_VERSION " -- GPU particle (truss) multi-label tetrahedral mesher\n"
                 "usage: %s (-i volume.{nii,nii.gz,jnii,bnii} | -i shapes.json | --shape NAME [--dim N]) [options]\n"
                 "  -o FILE          output mesh (.jmsh text / .bmsh binary)\n"
                 "  --mode M         what to run and write (default mesh):\n"
                 "                     mesh     a volume -> labelled tets (--faces: + the region surfaces)\n"
                 "                     surface  a volume -> only its region / exterior surfaces (MeshSurf: v1 v2 v3\n"
                 "                              inner outer; outer 0 = the exterior)\n"
                 "                     points   a volume -> the relaxed nodes, before tessellation (MeshNode +\n"
                 "                              NodeLabel / NodeType / NodePartner)\n"
                 "                     check    -i a mesh or surface (.jmsh .bmsh .off .stl .poly .step ..) -> a report: quality,\n"
                 "                              open / junction edges, self-intersections (exit 3 on problems)\n"
                 "                     optimize -i a labelled tet mesh (.jmsh .bmsh) -> the same regions, better\n"
                 "                              tets (flips, kites, collapses, Steiner points, smoothing; the\n"
                 "                              interfaces and the boundary are kept; -q guards the radius-edge)\n"
                 "                     inflate  -i a labelled tet mesh or surface (.jmsh .bmsh) + --inflate SETS ->\n"
                 "                              the same mesh with those surfaces inflated (as --inflate)\n"
                 "                     tessellate -i points (.xyz [x y z label], .off, .jmsh) -> their Delaunay tets\n"
                 "                              (the convex hull; labels: the nodes' most frequent); with --image\n"
                 "                              and v2mesh's labelled nodes (--mode points), the mesher's full\n"
                 "                              tessellation (labels, conformity repair, -q, ODT, optimiser)\n"
                 "                     cdt      -i closed, non-self-intersecting surfaces (.jmsh .bmsh .off .stl; a TetGen\n"
                 "                              PLC .poly .smesh; a CAD model .step .stp; shape constructs .json: their\n"
                 "                              exact surface, every crossing and knife edge kept) -> labelled tets with\n"
                 "                              the surfaces kept exactly (constrained Delaunay; regions as remesh;\n"
                 "                              then the optimiser unless --opt 0)\n"
                 "                     remesh   -i closed surfaces (.jmsh .off .stl .step ..; may self-intersect, overlap or be\n"
                 "                              oriented either way) -> labelled tets of the regions they enclose:\n"
                 "                              rasterized into per-region soft fields, then the whole mesher\n"
                 "                              (regions: MeshSurf inner / outer labels; one label per face, the\n"
                 "                              region it bounds; none: each enclosed cell a region)\n"
                 "                     repair   as remesh, writing the region surfaces: clean, closed, no\n"
                 "                              self-intersections\n"
                 "                     convert  -i any file the modes above read (a mesh, a surface, a PLC, a CAD\n"
                 "                              model) -> the same, as read (.jmsh / .bmsh)\n"
                 "  --faces          mesh / tessellate: also write the region surfaces (MeshSurf) with the tets\n"
                 "  --exact-tess     surface / repair: tessellate every node and run the quality stages (the\n"
                 "                   default tessellates only the surface nodes: about twice as fast)\n"
                 "  --cdt-fill H     --mode cdt: interior points on a lattice of spacing H inside the regions\n"
                 "                   (default --size, else 1.5 x the surface's mean edge; 0 = none)\n"
                 "  --step-tol MM    a STEP input (.step .stp): the chord tolerance of its tessellation\n"
                 "                   (default 0.05 %% of the model's size); --size caps its edge length\n"
                 "  --step-angle DEG a STEP input: the max turn of a segment / between triangles (default 15)\n"
                 "  --raster-voxel V remesh / repair: the raster spacing (default: the smaller of --size / 3\n"
                 "                   (else extent / 160) and half the input's mean edge)\n"
                 "  --manifold       no pinched edges: where two parts of a region touch only along an\n"
                 "                   edge (voxels of a label touching diagonally), one wedge of tets there\n"
                 "                   takes the other label -- the smaller (0 | L: the region's is removed)\n"
                 "  --nest L1,L2,..  (implies --manifold) labels outermost first, e.g. 3,4,5 (CSF GM WM): at\n"
                 "                   a pinch the inner label is joined (the outer layer has zero thickness\n"
                 "                   there), and a piece of an outer label this cuts off, enclosed by inner\n"
                 "                   ones, merges into them\n"
                 "  --overlap RULE   who owns a volume two regions claim -- surfaces that cross (cdt / remesh /\n"
                 "                   repair) or shape objects that overlap: nest (surfaces' default: the\n"
                 "                   smaller), split (halfway), max / min (label), order:L1,L2,.. (first\n"
                 "                   listed), union (one region), cells (each overlap a region of its own:\n"
                 "                   every surface kept), overwrite (shapes' default: later objects win)\n"
                 "  --auto-labels M  unlabelled surfaces: cell (default: each enclosed cell a region, outermost\n"
                 "                   first, then largest) or depth (the number of surfaces around it)\n"
                 "  --shape FILE.json  shape constructs (MCX Shapes: Grid Box Sphere Cylinder ..; JMesh Shape* /\n"
                 "                   CSG*): each object overwrites the ones before, all cut to the first;\n"
                 "                   meshed from their exact signed distance functions, sharp edges\n"
                 "                   and the curves where objects' surfaces cross pinned\n"
                 "  --shape-clip 0|1 shape constructs: cut the objects to the first (default 1)\n"
                 "  --shape-gap F    shape constructs: two objects' facing surfaces closer than about F/2 x\n"
                 "                   --size merge (a tangent contact: default 0.5; 0 = exact); one object's\n"
                 "                   own CSG is always exact\n"
                 "  --image FILE     --mode tessellate: the volume the nodes came from (or --shape NAME)\n"
                 "  --opt-rounds N   --mode optimize: rounds of the optimiser (default 3)\n"
                 "  --inflate SETS   after the mesh / surfaces are made, also write an inflated copy (as\n"
                 "                   FreeSurfer's mris_inflate): the boundary of each label set flattened\n"
                 "                   (implicit smoothing steps, the edges relaxed tangentially toward their\n"
                 "                   lengths, each closed surface kept at its area -- or its volume when\n"
                 "                   the tets move, so it fits the head); the surfaces alone by default,\n"
                 "                   with --inflate-move-mesh the tets moved along (outer boundary fixed;\n"
                 "                   no tet inverted) -- the regions then no longer follow the volume. SETS: [name=]L1+L2..[@L|@R][-E..][^S], sets by ',': @L / @R\n"
                 "                   the half left / right of the midline plane (fitted: the least of the\n"
                 "                   region across it, up to ~17 deg of yaw / roll); -E drops the part the label\n"
                 "                   E reaches before the seed S does (default: the first label; e.g. -5:\n"
                 "                   SIAM's cerebellar WM and lower brainstem). FreeSurfer inflates the\n"
                 "                   white surface (it follows the sulci to their fundi; a pial surface\n"
                 "                   bridges the closed ones, the lateral fissure over the insula): SIAM's\n"
                 "                   lh=2+4+6+7+8+9+10+11+12@L-5^1,rh=..@R-5^1. Presets (SIAM labels):\n"
                 "                   white (lh_white, rh_white: as above), pial or gm (lh_pial, rh_pial:\n"
                 "                   1+2+4+..@L-5), e.g. --inflate white,pial. Written as JGIFTI surfaces:\n"
                 "                   GIFTIData.<name>_inflated (and <name>, before: --inflate-orig) =\n"
                 "                   {MeshVertex3 {Data, Properties: SulcalDepth, Curvature}, MeshTri3 {Data}};\n"
                 "                   both positive in the sulci, as FreeSurfer's sulc / curv.\n"
                 "                   Unnamed: surface1, surface2, ..\n"
                 "  --inflate-out F  the inflated mesh (default <output>_inflated.<ext>)\n"
                 "  --inflate-iters N  smoothing steps (default 6)\n"
                 "  --inflate-dist K   weight of the tangential edge relaxation, 0 = none (default 0.5)\n"
                 "  --inflate-relax N  its passes after each step (default 10)\n"
                 "  --inflate-keep K   what each closed surface keeps: area, volume or auto (area for\n"
                 "                   surfaces alone, volume when the tets move; default auto)\n"
                 "  --inflate-substep N  steps between the tet mesh's moves (default 1)\n"
                 "  --inflate-move-mesh  the tets move with the surfaces (a moving mesh, experimental:\n"
                 "                   big steps invert tets and are held back); default: only the surfaces\n"
                 "                   inflate (much faster; the output holds only the JGIFTI surfaces)\n"
                 "  --inflate-surf-only  only the surfaces inflate (the default)\n"
                 "  --inflate-orig 0|1  also write each surface before inflating (pre-smoothed, as\n"
                 "                   FreeSurfer's ?h.white): <name>, the inflated one <name>_inflated sharing\n"
                 "                   its faces (MeshTri3.Data a _DataLink_; default 1)\n"
                 "  --inflate-tau T    > 0: implicit steps, (I + T L) X = X_old, each smoothing over\n"
                 "                   ~sqrt(T) edges (default 50); 0: explicit Laplacian steps\n"
                 "  --inflate-sulc-tau T  implicit: sulc against the surface smoothed this far (sum\n"
                 "                   of the steps' tau; the folds gone, the lobes kept; default 150)\n"
                 "  --inflate-cot 0|1  the implicit steps' weights: 0 uniform (the triangles even out:\n"
                 "                   the clean sulc pattern; default), 1 cotangent (mean curvature flow)\n"
                 "  --inflate-cot-finish N  surfaces alone: N small cotangent steps at the end, the\n"
                 "                   needles out without moving the vertices sideways (default 2)\n"
                 "  --inflate-finish N  surfaces alone: N Taubin passes at the end, the small cones and\n"
                 "                   dimples out (default 10)\n"
                 "  --inflate-presmooth N  Taubin passes on the surface first (FreeSurfer's smoothwm;\n"
                 "                   default 10): sulc, curv and the inflation start from it\n"
                 "  --inflate-sulc fs|ref  sulc: fs, each step's move along the normal summed (as\n"
                 "                   FreeSurfer's; default), ref the depth below the --inflate-sulc-tau surface\n"
                 "  --inflate-sulc-hp N  sulc high-passed: minus its mean over ~N rings (default 0 = off)\n"
                 "  --inflate-curv-avg N  curv (the mean curvature) averaged over N rings (default 10)\n"
                 "  --inflate-avg N    each step's displacement averaged N times over the surface\n"
                 "                   (FreeSurfer's n_averages; default 0)\n"
                 "  --size MM        default element size (default 3 x voxel)\n"
                 "  --hmin MM        smallest element size (default size/3)\n"
                 "  --hmax MM        largest element size (default size)\n"
                 "  --K K            elements per radian of curvature (default 3)\n"
                 "  --grad G         sizing gradient limit (default 0.3)\n"
                 "  --sigma S        indicator smoothing (voxels, default 1)\n"
                 "  --sigma-thin S   interface smoothing in thin layers (< 2-4 voxels; default 0.35, 0 = off)\n"
                 "  --surf-smooth N  volume-preserving smoothing of the region surfaces after the tessellation,\n"
                 "                   N passes (iso2mesh smoothsurf; default 0 = off); each interface with its own\n"
                 "                   nodes, junction curves along themselves, corners kept; no tet inverted\n"
                 "  --surf-smooth-method M  laplacianhc (default; Vollmer's HC), lowpass (Taubin) or laplacian\n"
                 "  --surf-smooth-alpha A   the step (default 0.5; HC: the pull to the original nodes)\n"
                 "  --surf-smooth-beta B    HC's correction weight (default 0.5)\n"
                 "  --thick B        thin layers: h <= local thickness / B (0 = off)\n"
                 "  --thin-floor V   smallest thin-layer size, voxels (default 0.5)\n"
                 "  --preserve M     keep each voxel's own label on top of the smoothed fields\n"
                 "                   by margin M (0 = off)\n"
                 "  --nseed N        coarse seeding levels (default 8)\n"
                 "  --iters N        max relaxation iterations (default 500)\n"
                 "  --fscale F       rest length / h (default 1.2)\n"
                 "  --fsurf F        rest length / h between interface nodes (default 1.0)\n"
                 "  --dt T           Jacobi relaxation factor, and FIRE's first step (default 0.5)\n"
                 "  --snap S         interior nodes within S*h of an interface join it (default 0.5)\n"
                 "  --relax M        relaxation step: fire (default; inertial, adaptive time step, FIRE,\n"
                 "                   Bitzek et al. 2006) or jacobi; --trap voxel always uses jacobi\n"
                 "  --fire-dtmax X   FIRE: largest time step, X times the first (default 2)\n"
                 "  --dptol T        stop relaxing when 99%% of the nodes move < T h per step (default\n"
                 "                   0.002; 0 = run all --iters)\n"
                 "  --thin B         seed thinning: before relaxing, drop each seed that has a kept one\n"
                 "                   of its interface / label closer than B*h (e.g. 0.7: coarser thin\n"
                 "                   layers next to fine interfaces, fewer nodes; default 0 = off)\n"
                 "  --lsize L:H,..   per-label element size (mm), e.g. 1:4,2:3 (default --size)\n"
                 "  --isize H|L:H|A:B:H,..  element size (mm) at interfaces only: every interface,\n"
                 "                   every interface of label L (0 = the outer surface), or the A|B\n"
                 "                   interface; --size / --lsize set the interiors, --grad the grading\n"
                 "                   (e.g. --size 6 --isize 0:2,3:4:1.5)\n"
                 "  --thresholds T1,T2,..  gray-scale input: label = number of thresholds <= intensity;\n"
                 "                   the interfaces are the iso-surfaces (0 = below T1 = exterior)\n"
                 "  --gray-sigma S   Gaussian pre-smoothing of the gray-scale input (voxels)\n"
                 "  a 4-D input (.jnii/.bnii/.nii[.gz]) is a tissue-probability map (TPM): the labels\n"
                 "  are the argmax of the class probabilities (exterior pockets filled)\n"
                 "  --tpm-exterior C,..  exterior channels (0-based; default: the ones named\n"
                 "                   background/air/bg/outside, else exterior = 1 - sum(tissues))\n"
                 "  --tpm-map L0,L1,..  label of each channel (0 = exterior; shared = summed)\n"
                 "  --tpm-spm6       merge the 18 siamize classes to SPM6 (GM WM CSF Bone Soft)\n"
                 "  --tpm-sigma S    Gaussian smoothing of the probabilities (voxels, default 0)\n"
                 "  --tpm-thresh T|L:T,..  per-label threshold (default 0.5 = the argmax): label =\n"
                 "                   argmax(p_l - t_l + 0.5), the fields (--tpm-fields) shifted alike, so\n"
                 "                   the a|b interface is at p_a - t_a = p_b - t_b; lower t_l grows label\n"
                 "                   l. T alone: every tissue label (vs the exterior, label 0)\n"
                 "  --tpm-pair A:B:T,..  label A's threshold against label B only (e.g. 1:13:0.3: gray\n"
                 "                   matter against dura): A's bias (0.5 - T) weighted by B's share of A's\n"
                 "                   competition at each voxel, so A's other interfaces stay put\n"
                 "  --tpm-gap A:B:C[+C..]:D,..  a layer of label B at least D mm thick between\n"
                 "                   labels A and C: the A voxels within D of C become B (e.g.\n"
                 "                   1:3:13:0.5: CSF between gray matter and dura, where the map has none)\n"
                 "  --tpm-fields     interfaces from the probabilities (smoothed p_a = p_b) instead\n"
                 "                   of the argmax labels' smoothed indicators\n"
                 "  --tpm-holes      keep the enclosed exterior pockets (default: filled with the\n"
                 "                   nearest tissue, as brain2mesh)\n"
                 "  --gpu [N]        relax on OpenCL device N (default: the first GPU)\n"
                 "  --jseed C        junction-line seeds, one per C x spacing cell (default 0.8, 0 = off)\n"
                 "  --no-corners     no fixed nodes where >= 4 labels meet\n"
                 "  --full-paths     paths in full in the mesh header's flags (_DataInfo_.CommandFlags;\n"
                 "                   default: the files' names only)\n"
                 "  --trap M         boundary trapping: smooth (sub-voxel interface, default) or\n"
                 "                   voxel (exact voxel faces: DDA walk + nearest staircase face)\n"
                 "  -q Q             max radius-edge ratio (TetGen / gpu_brain2mesh -q; default 2.0, 0 = off):\n"
                 "                   worse tets get their circumcentre inserted (on the interface if it\n"
                 "                   encroaches), and the optimiser may not create one\n"
                 "  --maxvol V       --mode cdt / optimize: largest tet volume (mm^3; TetGen -a): larger\n"
                 "                   tets get a point inserted (inside their region, never encroaching\n"
                 "                   a surface: the surfaces stay as they are -- --size bounds the tets\n"
                 "                   next to them)\n"
                 "  --opt 0|1        sliver repair: 3-2/2-3 flips, collapses, Steiner points (default 1)\n"
                 "  --smooth N       quality-guarded ODT passes over the interior nodes (default 5)\n"
                 "  --repair N       max restricted-Delaunay repair rounds (default 6)\n"
                 "  --dump-grid F    write labels / h / grade to a BJData .bnii (debug)\n"
                 "  --dump-nodes F   write the relaxed nodes (+label, type) to BJData (debug)\n"
                 "  --jdata 'k=v,..' JData encoding of the .jmsh/.bmsh (and --dump-grid) output:\n"
                 "%s"
                 "                   meshes: zlib, level 1 by default; --dump-grid labels: slabelac\n"
                 "  -v               progress\n"
                 "  --version        print the version\n"
                 "shapes:", exe, jdopt::help(std::string(19, ' ')).c_str());

    for (const std::string& s : tn::shape_names()) {
        std::fprintf(stderr, " %s", s.c_str());
    }

    std::fprintf(stderr, "\n");
}

// the command line into cfg: -1 to go on, else the exit code (--help, --version,
// a bad value)
int parse_args(int argc, char** argv, Config& cfg) {
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        cfg.given.push_back(a);
        auto next = [&]() -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "v2mesh: %s needs a value\n", a.c_str());
                std::exit(2);
            }
            return argv[++i];
        };

        if (a == "--version") {
            std::printf("v2mesh %s\n", V2M_VERSION);
            return 0;
        } else if (a == "-h" || a == "--help") {
            usage(argv[0]);
            return 0;
        } else if (a == "-i") {
            cfg.input = next();
        } else if (a == "--shape") {
            cfg.shape = next();
        } else if (a == "--dim") {
            cfg.dim = std::atoi(next());
        } else if (a == "-o") {
            cfg.output = next();
        } else if (a == "--size") {
            cfg.o.grid.hbase = static_cast<float>(std::atof(next()));
        } else if (a == "--hmin") {
            cfg.o.grid.hmin = static_cast<float>(std::atof(next()));
        } else if (a == "--hmax") {
            cfg.o.grid.hmax = static_cast<float>(std::atof(next()));
        } else if (a == "--K") {
            cfg.o.grid.K = static_cast<float>(std::atof(next()));
        } else if (a == "--grad") {
            cfg.o.grid.g = static_cast<float>(std::atof(next()));
        } else if (a == "--sigma") {
            cfg.o.grid.sigma = static_cast<float>(std::atof(next()));
        } else if (a == "--dump-grid") {
            cfg.o.dump_grid = next();
        } else if (a == "--dump-nodes") {
            cfg.o.dump_nodes = next();
        } else if (a == "--jdata") {
            const std::string spec = next();

            if (!jdopt::parse(jdopt::global(), spec)) {
                std::fprintf(stderr, "v2mesh: --jdata needs key=val settings: zip, level, thread, chunk, index, const,\n"
                             "shuffle, min, align (got '%s')\n", spec.c_str());
                return 2;
            }
        } else if (a == "--nseed") {
            cfg.o.relax.nseed = std::atoi(next());
        } else if (a == "--iters") {
            cfg.o.relax.max_iters = std::atoi(next());
        } else if (a == "--fscale") {
            cfg.o.relax.fscale = static_cast<float>(std::atof(next()));
        } else if (a == "--dt") {
            cfg.o.relax.dt = static_cast<float>(std::atof(next()));
        } else if (a == "--fsurf") {
            cfg.o.relax.fsurf = static_cast<float>(std::atof(next()));
        } else if (a == "--sigma-thin") {
            cfg.o.grid.sigma_thin = static_cast<float>(std::atof(next()));
        } else if (a == "--thick") {
            cfg.o.grid.thick = static_cast<float>(std::atof(next()));
        } else if (a == "--thin-floor") {
            cfg.o.grid.thin_floor = static_cast<float>(std::atof(next()));
        } else if (a == "--preserve") {
            cfg.o.grid.preserve = static_cast<float>(std::atof(next()));
        } else if (a == "--thin") {   // node thinning: drop nodes closer than B h to a kept one
            cfg.o.relax.thin = static_cast<float>(std::atof(next()));
        } else if (a == "--isize") {   // interface sizes: H | L:H | A:B:H [,...] (mm)
            cfg.o.grid.isize.parse(next());
        } else if (a == "--lsize") {   // per-label element size: L:H[,L:H...] (mm)
            std::string v = next();
            size_t p0 = 0;

            while (p0 < v.size()) {
                size_t p1 = v.find(',', p0);
                const std::string item = v.substr(p0, p1 == std::string::npos ? std::string::npos : p1 - p0);
                const size_t c = item.find(':');

                if (c == std::string::npos) {
                    throw std::runtime_error("--lsize wants L:H[,L:H...]");
                }

                const int l = std::atoi(item.substr(0, c).c_str());

                if (l < 0 || l > 65535) {
                    throw std::runtime_error("--lsize: bad label");
                }

                if (static_cast<int>(cfg.o.grid.hlab.size()) <= l) {
                    cfg.o.grid.hlab.resize(l + 1, 0.0f);
                }

                cfg.o.grid.hlab[l] = static_cast<float>(std::atof(item.substr(c + 1).c_str()));

                if (p1 == std::string::npos) {
                    break;
                }

                p0 = p1 + 1;
            }
        } else if (a == "--thresholds") {   // gray-scale iso-values: t1,t2,...
            cfg.o.thresholds.clear();
            std::string v = next();
            size_t p0 = 0;

            while (p0 <= v.size()) {
                const size_t p1 = v.find(',', p0);
                cfg.o.thresholds.push_back(static_cast<float>(std::atof(v.substr(p0, p1 - p0).c_str())));

                if (p1 == std::string::npos) {
                    break;
                }

                p0 = p1 + 1;
            }
        } else if (a == "--tpm-exterior") {
            cfg.tpm.exterior = int_list(next());
        } else if (a == "--tpm-map") {
            cfg.tpm.map = int_list(next());
        } else if (a == "--tpm-spm6") {
            cfg.tpm.spm6 = true;
        } else if (a == "--tpm-fields") {
            cfg.tpm.fields = true;
        } else if (a == "--tpm-holes") {
            cfg.tpm.fill_holes = false;
        } else if (a == "--tpm-sigma") {
            cfg.tpm.sigma = static_cast<float>(std::atof(next()));
        } else if (a == "--tpm-thresh") {   // T | L:T [,...]: per-label threshold bias
            tn::parse_tpm_thresh(next(), cfg.tpm);
        } else if (a == "--tpm-gap") {   // A:B:C[+C..]:D [,...]: a minimum B layer between A and C
            tn::parse_tpm_gap(next(), cfg.tpm);
        } else if (a == "--tpm-pair") {   // A:B:T [,...]: label A's threshold against label B only
            tn::parse_tpm_pair(next(), cfg.tpm);
        } else if (a == "--gray-sigma") {
            cfg.o.gray_sigma = static_cast<float>(std::atof(next()));
        } else if (a == "--gpu") {   // optional device index
            cfg.o.gpu = -1;

            if (i + 1 < argc && argv[i + 1][0] != '-') {
                cfg.o.gpu = std::atoi(argv[++i]);
            }
        } else if (a == "--jseed") {
            cfg.o.relax.jseed = static_cast<float>(std::atof(next()));
        } else if (a == "--full-paths") {   // (read by command_flags: the header's paths in full)
        } else if (a == "--no-corners") {
            cfg.o.relax.corners = false;
        } else if (a == "--trap") {
            const std::string m = next();

            if (m != "smooth" && m != "voxel") {
                throw std::runtime_error("--trap wants smooth or voxel");
            }

            cfg.o.relax.voxel_trap = m == "voxel";
        } else if (a == "--mode") {
            const std::string m = next();

            if (m != "mesh" && m != "surface" && m != "points" && m != "check" && m != "optimize" && m != "tessellate" &&
                    m != "remesh" && m != "repair" && m != "cdt" && m != "convert" && m != "inflate") {
                throw std::runtime_error("--mode wants mesh, surface, points, tessellate, optimize, inflate, cdt, remesh, "
                                         "repair, check or convert");
            }

            cfg.mode = m;
        } else if (a == "--faces") {
            cfg.faces = true;
        } else if (a == "--exact-tess") {
            cfg.exact_tess = true;
        } else if (a == "--cdt-fill") {
            cfg.cdt_fill = std::atof(next());
        } else if (a == "--step-tol") {
            cfg.step_tol = std::atof(next());
        } else if (a == "--step-angle") {
            cfg.step_angle = std::atof(next());
        } else if (a == "--manifold") {
            cfg.o.manifold = true;
        } else if (a == "--nest") {
            if (!tn::set_option(cfg.o, "nest", {}, next()) || cfg.o.nest.empty()) {
                std::fprintf(stderr, "v2mesh: --nest wants labels, outermost first (e.g. 3,4,5)\n");
                std::exit(2);
            }
        } else if (a == "--overlap") {
            if (!tn::set_option(cfg.o, "overlap", {}, next())) {
                std::fprintf(stderr, "v2mesh: bad --overlap (overwrite nest split max min union cells order:L1,L2,..)\n");
                std::exit(2);
            }
        } else if (a == "--auto-labels") {
            if (!tn::set_option(cfg.o, "autolabels", {}, next())) {
                std::fprintf(stderr, "v2mesh: --auto-labels wants cell or depth\n");
                std::exit(2);
            }
        } else if (a == "--shape-gap") {
            cfg.o.shape_gap = std::atof(next());
        } else if (a == "--shape-clip") {
            cfg.shape_clip = std::atoi(next()) != 0;
        } else if (a == "--raster-voxel") {
            cfg.raster_voxel = std::atof(next());
        } else if (a == "--image") {
            cfg.image = next();
        } else if (a == "--opt-rounds") {
            cfg.opt_rounds = std::atoi(next());
        } else if (a == "--inflate") {
            cfg.inflate = next();
            cfg.infl.sets = tn::parse_inflate_sets(cfg.inflate);
        } else if (a == "--inflate-out") {
            cfg.inflate_out = next();
        } else if (a == "--inflate-iters") {
            cfg.infl.iters = std::max(1, std::atoi(next()));
        } else if (a == "--inflate-dist") {
            cfg.infl.dist = std::max(0.0, std::atof(next()));
        } else if (a == "--inflate-relax") {
            cfg.infl.relax = std::max(0, std::atoi(next()));
        } else if (a == "--inflate-keep") {
            const std::string k = next();

            if (k != "area" && k != "volume" && k != "auto") {
                throw std::runtime_error("--inflate-keep wants area, volume or auto");
            }

            cfg.infl.keep = k == "area" ? 1 : k == "volume" ? 2 : 0;
        } else if (a == "--inflate-surf-only") {
            cfg.infl.move_mesh = false;
        } else if (a == "--inflate-orig") {
            cfg.infl.orig = std::atoi(next()) != 0;
        } else if (a == "--inflate-move-mesh") {
            cfg.infl.move_mesh = true;
        } else if (a == "--inflate-cot") {
            cfg.infl.cot = std::atoi(next()) != 0;
        } else if (a == "--inflate-cot-finish") {
            cfg.infl.cot_finish = std::max(0, std::atoi(next()));
        } else if (a == "--inflate-finish") {
            cfg.infl.finish = std::max(0, std::atoi(next()));
        } else if (a == "--inflate-presmooth") {
            cfg.infl.presmooth = std::max(0, std::atoi(next()));
        } else if (a == "--inflate-sulc") {
            const std::string k = next();

            if (k != "fs" && k != "ref") {
                throw std::runtime_error("--inflate-sulc wants fs or ref");
            }

            cfg.infl.sulc_fs = k == "fs";
        } else if (a == "--inflate-curv-avg") {
            cfg.infl.curv_avg = std::max(0, std::atoi(next()));
        } else if (a == "--inflate-sulc-hp") {
            cfg.infl.sulc_hp = std::max(0, std::atoi(next()));
        } else if (a == "--inflate-sulc-tau") {
            cfg.infl.sulc_tau = std::max(0.0, std::atof(next()));
        } else if (a == "--inflate-tau") {
            cfg.infl.tau = std::max(0.0, std::atof(next()));
        } else if (a == "--inflate-avg") {
            cfg.infl.averages = std::max(0, std::atoi(next()));
        } else if (a == "--inflate-substep") {
            cfg.infl.substep = std::max(1, std::atoi(next()));
        } else if (a == "--relax") {
            const std::string m = next();

            if (m != "jacobi" && m != "fire") {
                throw std::runtime_error("--relax wants jacobi or fire");
            }

            cfg.o.relax.fire = m == "fire";
        } else if (a == "--dptol") {
            cfg.o.relax.dptol = static_cast<float>(std::atof(next()));
        } else if (a == "--fire-dtmax") {
            cfg.o.relax.fire_dtmax = static_cast<float>(std::atof(next()));
        } else if (a == "--snap") {
            cfg.o.relax.snap = static_cast<float>(std::atof(next()));
        } else if (a == "-q" || a == "--quality" || a == "--reratio") {
            cfg.o.q = std::atof(next());
        } else if (a == "--maxvol") {
            cfg.o.maxvol = std::atof(next());
        } else if (a == "--surf-smooth") {
            cfg.o.surf_smooth.iters = std::atoi(next());
        } else if (a == "--surf-smooth-method") {
            cfg.o.surf_smooth.method = next();

            if (cfg.o.surf_smooth.method != "laplacianhc" && cfg.o.surf_smooth.method != "lowpass" && cfg.o.surf_smooth.method != "laplacian") {
                throw std::runtime_error("--surf-smooth-method wants laplacianhc, lowpass or laplacian");
            }
        } else if (a == "--surf-smooth-alpha") {
            cfg.o.surf_smooth.alpha = std::atof(next());
        } else if (a == "--surf-smooth-beta") {
            cfg.o.surf_smooth.beta = std::atof(next());
        } else if (a == "--opt") {
            cfg.o.opt = std::atoi(next()) != 0;
        } else if (a == "--smooth") {
            cfg.o.smooth = std::atoi(next());
        } else if (a == "--repair") {
            cfg.o.max_repair = std::atoi(next());
        } else if (a == "-v") {
            cfg.o.relax.verbose = true;
        } else {
            std::fprintf(stderr, "v2mesh: unknown argument '%s'\n", a.c_str());
            usage(argv[0]);
            return 2;
        }
    }

    return -1;
}

}  // namespace

// --inflate: an inflated copy of mesh m to cfg.inflate_out (default <output>_inflated.<ext>)
int write_inflated(const Config& cfg, tn::Mesh m) {
    std::string out = cfg.inflate_out;

    if (out.empty()) {
        const size_t dot = cfg.output.find_last_of('.');
        const size_t sl = cfg.output.find_last_of("/\\");
        out = dot != std::string::npos && (sl == std::string::npos || dot > sl)
              ? cfg.output.substr(0, dot) + "_inflated" + cfg.output.substr(dot) : cfg.output + "_inflated.jmsh";
    }

    tn::InflateParams p = cfg.infl;
    p.verbose = cfg.o.relax.verbose;
    tn::InflateStats st;
    tn::inflate_mesh(m, p, st);

    if (!p.move_mesh) {   // only the inflated surfaces: the rest did not move with them
        m.tets.clear();
        m.tet_labels.clear();
        m.tris.clear();
        m.tri_labels.clear();
        m.nodes.clear();
    }
    V2M_FPRINTF(stderr, "[infl]  %s: %zu surface nodes (%zu pinch copies), %zu faces, %zu tets excluded, %zu cleaned (%zu surfaces, "
               "%zu closed, keeping their %s: %.0f cm2, %.0f mL); %d steps%s%s; tets: %zu moved, %zu held on the boundary, "
               "smallest volume ratio %.3g; %zu faces folded; sulc %.2f .. %.2f mm  (%.0f ms)\n",
               cfg.inflate.c_str(), st.surf_nodes, st.split, st.surf_faces, st.excluded, st.cleaned, st.components, st.closed,
               st.by_area ? "area" : "volume", st.area / 100.0, st.volume / 1000.0, st.iters_done,
               st.shortened ? (", " + std::to_string(st.shortened) + " shortened").c_str() : "",
               st.stopped ? ", stopped (a further step would invert a tet)" : "", st.free_nodes, st.fixed_nodes,
               st.min_vol_ratio, st.folds, st.sulc_min, st.sulc_max, st.ms);
    tn::write_jmesh_auto(out, m);
    std::string names;

    for (const auto& sf : m.surfaces) {
        names += (names.empty() ? "" : ", ") + sf.name;
    }

    V2M_FPRINTF(stderr, "[output] %s written: the inflated mesh + the JGIFTI surfaces %s (SulcalDepth, Curvature)\n", out.c_str(), names.c_str());
    return 0;
}

// The flags as the meshes' header records them (_DataInfo_.CommandFlags): the
// arguments but the program, -i / -o and their files (the mesh is that file,
// the input is named elsewhere), each other path (one with a / or \\, not
// inline JSON) as its file name unless --full-paths -- a shared mesh does not
// carry the folders it was made in
std::vector<std::string> command_flags(int argc, char** argv) {
    bool full = false;

    for (int i = 1; i < argc; ++i) {
        full = full || std::string(argv[i]) == "--full-paths";
    }

    std::vector<std::string> flags;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];

        if (a == "-i" || a == "-o") {
            ++i;   // (and its file)
            continue;
        }

        if (a == "--full-paths") {
            continue;
        }

        if (!full && !a.empty() && a[0] != '{' && a[0] != '[' && a.find_first_of("/\\") != std::string::npos) {
            a = a.substr(a.find_last_of("/\\") + 1);
        }

        flags.push_back(a);
    }

    return flags;
}

int main(int argc, char** argv) {
    Config cfg;
    int rc = -1;
    tn::set_jmesh_flags(command_flags(argc, argv));

    try {
        rc = parse_args(argc, argv, cfg);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "v2mesh: %s\n", e.what());
        rc = 2;
    }

    if (rc >= 0) {
        return rc;
    }

    if (cfg.input.empty() && cfg.shape.empty() && cfg.image.empty()) {
        usage(argv[0]);
        return 2;
    }

    tn::set_step_options(cfg.step_tol, cfg.step_angle, cfg.o.grid.hbase);
    tn::set_shape_options(cfg.shape_clip, cfg.o.shape_overlap);

    typedef std::chrono::steady_clock clk;
    auto ms = [](clk::time_point a) {
        return std::chrono::duration<double, std::milli>(clk::now() - a).count();
    };

    if (cfg.mode == "convert") {   // any mesh / surface / PLC / CAD file, as read, to -o
        if (cfg.input.empty() || cfg.output.empty()) {
            std::fprintf(stderr, "v2mesh: --mode convert wants -i FILE and -o OUTPUT (.jmsh .bmsh)\n");
            return 2;
        }

        try {
            const tn::Mesh m = tn::read_mesh(cfg.input);
            tn::write_jmesh_auto(cfg.output, m);
            V2M_FPRINTF(stderr, "[output] %s written: %lld nodes, %lld triangles, %lld tets\n", cfg.output.c_str(),
                        static_cast<long long>(m.numNodes()), static_cast<long long>(m.numTris()),
                        static_cast<long long>(m.numTets()));
            return 0;
        } catch (const std::exception& e) {
            V2M_FPRINTF(stderr, "v2mesh: fatal: %s\n", e.what());
            return 1;
        }
    }

    if (cfg.mode == "check") {   // a mesh or a surface: a report, no meshing
        if (cfg.input.empty()) {
            std::fprintf(stderr, "v2mesh: --mode check wants -i MESH (.jmsh .bmsh .off .stl)\n");
            return 2;
        }

        try {
            const tn::Mesh m = tn::read_mesh(cfg.input);
            const tn::MeshReport rep = tn::check_mesh(m);
            tn::print_report(rep, cfg.input);
            return rep.ok() ? 0 : 3;
        } catch (const std::exception& e) {
            V2M_FPRINTF(stderr, "v2mesh: fatal: %s\n", e.what());
            return 1;
        }
    }

    if (cfg.mode == "optimize") {   // a labelled tet mesh: the optimiser alone
        if (cfg.input.empty()) {
            std::fprintf(stderr, "v2mesh: --mode optimize wants -i MESH (.jmsh .bmsh with MeshElem)\n");
            return 2;
        }

        try {
            tn::Mesh m = tn::read_mesh(cfg.input);
            tn::print_report(tn::check_mesh(m), cfg.input + " (before)");
            tn::OptParams op;
            op.q = cfg.o.q;
            op.refine = cfg.o.q;
            op.maxvol = cfg.o.maxvol;
            op.max_rounds = cfg.opt_rounds;
            op.verbose = cfg.o.relax.verbose;
            tn::OptStats os;
            const auto t0 = clk::now();
            tn::optimize_tets(m, op, os);

            if (cfg.o.manifold) {
                tn::ManifoldStats ms;
                tn::make_manifold(m.tets, m.tet_labels, m.nodes, cfg.o.nest, ms);
                tn::compact_nodes(m);
                V2M_FPRINTF(stderr, "[manif] %zu pinched edges -> %zu: %zu tets relabelled, %zu removed, %zu pockets merged\n",
                           ms.pinched_before, ms.pinched_after, ms.relabelled, ms.removed, ms.pockets);
            }
            V2M_FPRINTF(stderr, "[opt]   %d circumcentres (-q %.3g, %d rounds), %d 3-2 + %d 2-3 flips, %d kites flattened, "
                       "%d collapses, %d Steiner points, %d moves (%d rounds, %.0f ms)\n", os.refined, op.refine,
                       os.refine_rounds, os.flips32, os.flips23, os.kites, os.collapses, os.steiner, os.moves, os.rounds, ms(t0));
            const tn::MeshReport after = tn::check_mesh(m);
            tn::print_report(after, "optimised");

            if (!cfg.output.empty()) {
                tn::write_jmesh_auto(cfg.output, m);
                V2M_FPRINTF(stderr, "[output] %s written: %zu nodes, %zu tets\n", cfg.output.c_str(), m.nodes.size() / 3,
                           m.tets.size() / 4);
            }

            return after.ok() ? 0 : 3;
        } catch (const std::exception& e) {
            V2M_FPRINTF(stderr, "v2mesh: fatal: %s\n", e.what());
            return 1;
        }
    }

    if (cfg.mode == "inflate") {   // a mesh -> its inflated copy
        if (cfg.input.empty() || cfg.inflate.empty()) {
            std::fprintf(stderr, "v2mesh: --mode inflate wants -i MESH (.jmsh .bmsh) and --inflate SETS\n");
            return 2;
        }

        try {
            Config c = cfg;

            if (c.inflate_out.empty()) {
                c.inflate_out = c.output;
            }

            if (c.inflate_out.empty()) {
                std::fprintf(stderr, "v2mesh: --mode inflate wants -o (or --inflate-out)\n");
                return 2;
            }

            return write_inflated(c, tn::read_mesh(cfg.input));
        } catch (const std::exception& e) {
            V2M_FPRINTF(stderr, "v2mesh: fatal: %s\n", e.what());
            return 1;
        }
    }

    if (cfg.mode == "cdt") {   // surfaces -> constrained Delaunay tets
        if (cfg.input.empty()) {
            std::fprintf(stderr, "v2mesh: --mode cdt wants -i SURFACES (.jmsh .bmsh .off .stl .poly .smesh .step) or SHAPES (.json)\n");
            return 2;
        }

        try {
            const tn::Mesh surf = read_surfaces(cfg.input);
            tn::Mesh m;
            tn::CdtStats cs;
            tn::OptStats os;
            const double fill = tn::run_cdt(surf, cfg.o, cfg.cdt_fill, cfg.opt_rounds, m, cs, os);
            V2M_FPRINTF(stderr, "[cdt]   %s\n", cs.labels.c_str());

            if (!surf.seed_holes.empty() || !surf.seed_regions.empty()) {
                V2M_FPRINTF(stderr, "[cdt]   PLC seeds: %zu of %zu regions, %zu of %zu holes in a compartment\n",
                            cs.seeded_regions, surf.seed_regions.size() / 4, cs.seeded_holes, surf.seed_holes.size() / 3);
            }
            V2M_FPRINTF(stderr, "[cdt]   %zu vertices, %zu triangles (%zu junction edges) + %zu interior points (spacing %.4g) -> "
                       "%zu tets in %zu of %zu compartments; %zu recovery Steiner points, %zu welded, %zu degenerate dropped  "
                       "(%.0f ms)\n", cs.plc_vertices, cs.plc_triangles, cs.junction_edges, cs.interior, fill, m.tets.size() / 4,
                       cs.kept_compartments, cs.compartments, cs.steiner, cs.welded, cs.degenerate, cs.ms);

            if (cfg.o.opt) {
                V2M_FPRINTF(stderr, "[opt]   %d circumcentres (-q), %d 3-2 + %d 2-3 flips, %d collapses, %d Steiner points, "
                           "%d moves\n", os.refined, os.flips32, os.flips23, os.collapses, os.steiner, os.moves);
            }

            const tn::MeshReport rep = tn::check_mesh(m);
            tn::print_report(rep, "cdt");

            if (!cfg.output.empty()) {
                if (cfg.faces) {
                    std::vector<int32_t> f;
                    tn::extract_faces(m.tets, m.tet_labels, m.nodes, f);

                    for (size_t i = 0; i + 4 < f.size(); i += 5) {
                        m.tris.insert(m.tris.end(), f.begin() + static_cast<std::ptrdiff_t>(i), f.begin() + static_cast<std::ptrdiff_t>(i) + 3);
                        m.tri_labels.push_back(f[i + 3]);
                        m.tri_labels.push_back(f[i + 4]);
                    }
                }

                tn::write_jmesh_auto(cfg.output, m);
                V2M_FPRINTF(stderr, "[output] %s written: %zu nodes, %zu tets\n", cfg.output.c_str(), m.nodes.size() / 3,
                           m.tets.size() / 4);
            }

            return rep.ok() ? 0 : 3;
        } catch (const std::exception& e) {
            V2M_FPRINTF(stderr, "v2mesh: fatal: %s\n", e.what());
            return 1;
        }
    }

    if (cfg.mode == "tessellate" && cfg.image.empty() && cfg.shape.empty()) {   // points -> Delaunay tets
        if (cfg.input.empty()) {
            std::fprintf(stderr, "v2mesh: --mode tessellate wants -i POINTS (.xyz .off .jmsh)\n");
            return 2;
        }

        try {
            tn::Mesh m = tn::read_mesh(cfg.input);
            const auto t0 = clk::now();
            tn::tessellate_points(m, cfg.o.gpu);
            V2M_FPRINTF(stderr, "[tess]  %zu points -> %zu Delaunay tets%s  (%.0f ms)\n", m.nodes.size() / 3, m.tets.size() / 4,
                       m.node_labels.empty() ? "" : ", labelled from the nodes", ms(t0));
            tn::print_report(tn::check_mesh(m), "tessellated");

            if (!cfg.output.empty()) {
                if (cfg.faces) {
                    std::vector<int32_t> f;
                    tn::extract_faces(m.tets, m.tet_labels, m.nodes, f);

                    for (size_t i = 0; i + 4 < f.size(); i += 5) {
                        m.tris.insert(m.tris.end(), f.begin() + static_cast<std::ptrdiff_t>(i), f.begin() + static_cast<std::ptrdiff_t>(i) + 3);
                        m.tri_labels.push_back(f[i + 3]);
                        m.tri_labels.push_back(f[i + 4]);
                    }
                }

                tn::write_jmesh_auto(cfg.output, m);
                V2M_FPRINTF(stderr, "[output] %s written: %zu nodes, %zu tets\n", cfg.output.c_str(), m.nodes.size() / 3,
                           m.tets.size() / 4);
            }

            return 0;
        } catch (const std::exception& e) {
            V2M_FPRINTF(stderr, "v2mesh: fatal: %s\n", e.what());
            return 1;
        }
    }

    // --mode tessellate --image: the given labelled nodes, meshed against the image
    tn::Nodes given_nodes;
    std::vector<double> given_world;

    if (cfg.mode == "tessellate") {
        try {
            const tn::Mesh pts = tn::read_mesh(cfg.input);
            const size_t n = pts.nodes.size() / 3;

            if (pts.node_labels.size() != n) {
                throw std::runtime_error(cfg.input + ": --image wants labelled nodes (NodeLabel; e.g. from --mode points)");
            }

            given_world = pts.nodes;
            given_nodes.lab.resize(n);
            given_nodes.typ.assign(n, 0);
            given_nodes.part.assign(2 * n, 0xFFFF);
            given_nodes.part3.assign(n, 0xFFFF);

            for (size_t i = 0; i < n; ++i) {
                given_nodes.lab[i] = static_cast<uint16_t>(pts.node_labels[i]);

                if (pts.node_types.size() == n) {
                    given_nodes.typ[i] = static_cast<uint8_t>(pts.node_types[i]);
                }

                if (pts.node_partners.size() == 3 * n) {
                    auto l = [](int32_t x) {
                        return x < 0 ? static_cast<uint16_t>(0xFFFF) : static_cast<uint16_t>(x);
                    };
                    given_nodes.part[2 * i] = l(pts.node_partners[3 * i]);
                    given_nodes.part[2 * i + 1] = l(pts.node_partners[3 * i + 1]);
                    given_nodes.part3[i] = l(pts.node_partners[3 * i + 2]);
                }
            }
        } catch (const std::exception& e) {
            V2M_FPRINTF(stderr, "v2mesh: fatal: %s\n", e.what());
            return 1;
        }

        cfg.input = cfg.image;   // the volume below is the image (or --shape)
    }

    try {
        tn::LabelVolume lv;
        cfg.o.tpm = cfg.tpm;

        if (cfg.mode == "remesh" || cfg.mode == "repair") {   // surfaces -> soft fields -> the mesher
            if (cfg.input.empty()) {
                throw std::runtime_error("--mode " + cfg.mode + " wants -i SURFACES (.jmsh .bmsh .off .stl)");
            }

            const tn::Mesh surf = read_surfaces(cfg.input);
            tn::RasterStats rs;
            tn::remesh_volume(surf, cfg.raster_voxel, cfg.o, lv, rs);
            V2M_FPRINTF(stderr, "[remesh] %s%s\n", rs.labels.c_str(), rs.flood ? "; cells flooded on the raster" : "");
            V2M_FPRINTF(stderr, "[remesh] %zu faces (%zu reoriented; %zu exposed faces / parts, the rest buried) -> %d region(s)%s "
                       "on a %d x %d x %d raster of %.4g  (%.0f ms)\n", rs.faces, rs.flipped, rs.boundary_faces, rs.regions,
                       rs.shells ? (" of " + std::to_string(rs.shells) + " shells").c_str() : "", rs.nx, rs.ny, rs.nz, rs.voxel, rs.ms);
            cfg.mode = cfg.mode == "repair" ? "surface" : "mesh";
        } else if ((!cfg.input.empty() && tn::is_shape_json_file(cfg.input)) ||
                   (cfg.input.empty() && cfg.shape.size() > 5 && cfg.shape.compare(cfg.shape.size() - 5, 5, ".json") == 0)) {
            // shape constructs: the labels' analytic fields
            const auto tl = clk::now();
            tn::ShapeScene sc;
            tn::shapes_volume(cfg.input.empty() ? cfg.shape : cfg.input, cfg.raster_voxel, cfg.shape_clip, cfg.o, lv, sc);

            for (const auto& s : sc.objects) {
                V2M_FPRINTF(stderr, "[shape] %s\n", s.c_str());
            }

            V2M_FPRINTF(stderr, "[shape] %zu objects, labels 0..%d%s; domain [%.4g %.4g %.4g] - [%.4g %.4g %.4g]; a %d x %d x %d "
                       "raster of %.4g; %zu brick programs, %.1f MB  (%.0f ms)\n", sc.objects.size(), sc.nlab - 1,
                       sc.clip ? ", cut to the first" : "", sc.lo[0], sc.lo[1], sc.lo[2], sc.hi[0], sc.hi[1], sc.hi[2], lv.nx, lv.ny,
                       lv.nz, lv.voxelsize[0], sc.brick_programs, lv.sdf.size() * 4.0 / 1048576.0, ms(tl));
        } else if (!cfg.input.empty()) {
            const auto tl = clk::now();
            size_t filled = 0;
            lv = tn::load_volume_file(cfg.input, cfg.o, &filled);

            if (!lv.soft_volume.empty()) {
                V2M_FPRINTF(stderr, "[tpm]   tissue probabilities -> labels 0..%d (argmax%s); %zu enclosed exterior voxels "
                           "filled  (%.0f ms)\n", lv.maxlabel, cfg.tpm.fields ? ", probability interfaces" : "", filled,
                           ms(tl));
            }
        } else {
            lv = tn::make_shape(cfg.shape, cfg.dim);
        }

        if (lv.nz == 1 && cfg.mode != "mesh") {
            throw std::runtime_error("a single-slice (2-D) input: only --mode mesh");
        }

        if (lv.nz == 1) {   // a single slice: the 2-D mesher (triangles)
            auto given = [&](const char* f) {
                return std::find(cfg.given.begin(), cfg.given.end(), f) != cfg.given.end();
            };
            tn::Image2D im;
            im.nx = lv.nx;
            im.ny = lv.ny;
            im.vs = { { lv.voxelsize[0], lv.voxelsize[1] } };
            im.affine = { { lv.affine[0], lv.affine[1], lv.affine[3], lv.affine[4], lv.affine[5], lv.affine[7] } };

            if (!lv.gray.empty() && (!cfg.o.thresholds.empty() || !lv.thresholds.empty())) {   // gray-scale
                im.gray = lv.gray;
                im.thresholds = cfg.o.thresholds.empty() ? lv.thresholds : cfg.o.thresholds;
            } else {
                im.lab = lv.data;
            }

            tn::Mesh2DOptions o2;
            o2.size = cfg.o.grid.hbase;
            o2.hmin = cfg.o.grid.hmin;
            o2.hmax = cfg.o.grid.hmax;
            o2.hlab = cfg.o.grid.hlab;
            o2.isize = cfg.o.grid.isize;
            o2.gray_sigma = cfg.o.gray_sigma;
            o2.verbose = cfg.o.relax.verbose;

            if (given("--K")) {
                o2.K = cfg.o.grid.K;
            }

            if (given("--grad")) {
                o2.grad = cfg.o.grid.g;
            }

            if (given("--sigma")) {
                o2.sigma = cfg.o.grid.sigma;
            }

            if (given("--iters")) {
                o2.iters = cfg.o.relax.max_iters;
            }

            if (given("--repair")) {
                o2.repair = cfg.o.max_repair;
            }

            if (given("--smooth")) {
                o2.smooth = cfg.o.smooth;
            }

            tn::Mesh2D M;
            tn::Mesh2DStats st;
            tn::mesh2d(im, o2, M, st);
            V2M_FPRINTF(stderr, "[2d]    %d x %d pixels -> %zu nodes, %zu triangles (%zu junctions, %d iterations, %zu repairs); "
                       "conformity: %zu bad edges, %zu spanning; min angle %.1f deg, q min %.3f p5 %.3f median %.3f  "
                       "(%.0f ms)\n", im.nx, im.ny, st.nodes, st.tris, st.junctions, st.iterations, st.repairs,
                       st.bad_edges, st.spanning, st.min_angle, st.q_min, st.q_p5, st.q_median, st.ms_total);

            if (!cfg.output.empty()) {
                tn::Mesh out;

                for (size_t v = 0; v < M.node.size() / 2; ++v) {
                    out.nodes.insert(out.nodes.end(), { M.node[2 * v], M.node[2 * v + 1], 0.0 });
                }

                out.tris = M.tri;

                for (int32_t l : M.label) {
                    out.tri_labels.insert(out.tri_labels.end(), { l, l });
                }

                tn::write_jmesh_auto(cfg.output, out);
                V2M_FPRINTF(stderr, "[output] %s written (MeshSurf: v1 v2 v3 label label)\n", cfg.output.c_str());
            }

            return 0;
        }

        cfg.o.report = true;
        cfg.o.stop_after_relax = cfg.mode == "points";
        cfg.o.surface_only = cfg.mode == "surface" && !cfg.exact_tess;   // (repair is surface by now)

        if (cfg.mode == "tessellate") {   // the given nodes, in this image's grid frame
            tn::world_to_nodes(lv, given_world, given_nodes.P);
            cfg.o.start_nodes = &given_nodes;
        }

        tn::PipelineResult r;
        tn::run_pipeline(lv, cfg.o, r);

        if (!cfg.output.empty()) {   // nodes to world coordinates through the affine
            tn::Mesh out;
            tn::nodes_to_world(lv, r.mesh, out.nodes);
            const auto tw = clk::now();
            std::string what;

            if (cfg.mode == "points") {   // the relaxed nodes and their labels
                const tn::Nodes& nd = r.nodes;
                const size_t n = nd.size();
                out.node_labels.resize(n);
                out.node_types.resize(n);
                out.node_partners.resize(3 * n);

                for (size_t i = 0; i < n; ++i) {
                    auto lab = [](uint16_t l) {
                        return l == 0xFFFF ? -1 : static_cast<int32_t>(l);
                    };
                    out.node_labels[i] = nd.lab[i];
                    out.node_types[i] = nd.typ[i];
                    out.node_partners[3 * i] = nd.typ[i] >= 1 ? lab(nd.part[2 * i]) : -1;
                    out.node_partners[3 * i + 1] = nd.typ[i] >= 2 ? lab(nd.part[2 * i + 1]) : -1;
                    out.node_partners[3 * i + 2] = nd.typ[i] >= 3 && i < nd.part3.size() ? lab(nd.part3[i]) : -1;
                }

                what = "MeshNode + NodeLabel / NodeType / NodePartner";
            } else {
                if (cfg.mode == "mesh" || cfg.mode == "tessellate") {
                    out.tets = r.mesh.tets;
                    out.tet_labels = r.mesh.label;
                    what = "MeshElem";
                }

                if (cfg.mode == "surface" || cfg.faces) {
                    std::vector<int32_t> f;
                    tn::extract_mesh_faces(lv, r.mesh, out.nodes, f);

                    for (size_t i = 0; i + 4 < f.size(); i += 5) {
                        out.tris.insert(out.tris.end(), f.begin() + static_cast<std::ptrdiff_t>(i),
                                        f.begin() + static_cast<std::ptrdiff_t>(i) + 3);
                        out.tri_labels.push_back(f[i + 3]);
                        out.tri_labels.push_back(f[i + 4]);
                    }

                    what += std::string(what.empty() ? "" : " + ") + "MeshSurf (v1 v2 v3 inner outer)";
                }

                if (cfg.mode == "surface") {   // only the surfaces' own nodes
                    tn::compact_nodes(out);
                }
            }

            tn::write_jmesh_auto(cfg.output, out);
            V2M_FPRINTF(stderr, "[output] %s written: %zu nodes, %s  (%.0f ms)\n", cfg.output.c_str(), out.nodes.size() / 3,
                       what.c_str(), ms(tw));

            if (!cfg.inflate.empty()) {
                write_inflated(cfg, out);
            }
        }
    } catch (const std::exception& e) {
        V2M_FPRINTF(stderr, "v2mesh: fatal: %s\n", e.what());
        return 1;
    }

    return 0;
}
