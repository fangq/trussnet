// SPDX-License-Identifier: GPL-3.0-or-later
//
// v2mesh -- Copyright (C) 2026  Qianqian Fang <q.fang at neu.edu>
// (adapted from gpu_brain2mesh, same author, GPL-3.0-or-later)
//
// jmesh.cpp -- JMesh (.jmsh/.bmsh) writer. See jmesh.h.

#include "v2m_jmesh.h"

#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <vector>

#include "jdai_opt.h"   // jdai (JSON / BJData / JData, codecs) and the --jdata settings

namespace tn {

namespace {

using neurojson::jdata;

// An N-D array (row-major, shape in elements, e.g. {N, 3}) over the elements of v,
// moved into the value (not copied); the writer annotates and compresses it as the
// --jdata settings say (zlib, level 1, by default: ~3x faster than the default level
// for a slightly larger file; one standard zlib stream for every JData reader)
template <typename T>
jdata nd_array(std::vector<T>&& v, const std::vector<int64_t>& shape) {
    std::shared_ptr<std::vector<T> > keep = std::make_shared<std::vector<T> >(std::move(v));
    return jdai::wrap(keep->data(), std::vector<std::uint64_t>(shape.begin(), shape.end()), jdai::Order::RowMajor, keep);
}

// the same over memory that outlives the write (the mesh's own arrays): not copied
template <typename T>
jdata nd_view(const std::vector<T>& v, const std::vector<int64_t>& shape) {
    return jdai::wrap(const_cast<T*>(v.data()), std::vector<std::uint64_t>(shape.begin(), shape.end()));
}

// write the document: JSON text (.jmsh; payloads base64) or BJData (.bmsh), the
// arrays annotated and compressed as the --jdata settings say (zlib, level 1)
void write_root(const std::string& path, const jdata& root, bool binary) {
    jdai::SaveOptions o = jdopt::save_options("zlib", 0, 1);
    o.format = binary ? jdai::Format::BJData : jdai::Format::JSON;

    try {
        jdai::save(path, root, o);
    } catch (const std::exception& e) {
        throw std::runtime_error("cannot write " + path + ": " + e.what());
    }
}

// Encode one mesh as a JSON object: MeshNode, then whichever of MeshElem
// (tets), MeshTri (triangles) and MeshSurf (quads) it has -- tets and
// triangles together when both are present (a volume mesh and its region
// surfaces) -- and the node attributes (NodeLabel / NodeType / NodePartner)
// when tracked. Used both at the document root (single mesh) and nested under
// a per-tissue key (shells).
jdata mesh_to_json(const Mesh& mesh) {
    const int64_t nnode = mesh.numNodes();
    jdata obj = jdata::object();
    const bool bare = nnode == 0 && !mesh.surfaces.empty();   // (named surfaces alone: no empty root mesh)

    // MeshNode: N x 3 float64, already row-major (x,y,z per node).
    if (!bare) {
        obj["MeshNode"] = nd_view(mesh.nodes, { nnode, 3 });
    }

    auto int_array = [&](std::vector<int32_t> v, int64_t rows, int64_t cols) {
        std::vector<int64_t> shape = cols == 1 ? std::vector<int64_t> { rows } : std::vector<int64_t> { rows, cols };
        return nd_array(std::move(v), shape);
    };

    // Tetrahedra: MeshElem, M x 4 (1-based) + a per-tet tissue-label column -> M x 5.
    if (mesh.isTet()) {
        const int64_t nt = mesh.numTets();
        std::vector<int32_t> el(static_cast<size_t>(nt) * 5);

        for (int64_t t = 0; t < nt; ++t) {
            for (int c = 0; c < 4; ++c) {
                el[static_cast<size_t>(t) * 5 + c] = mesh.tets[static_cast<size_t>(t) * 4 + c] + 1;
            }

            el[static_cast<size_t>(t) * 5 + 4] =
                mesh.tet_labels.empty() ? 1 : mesh.tet_labels[static_cast<size_t>(t)];
        }

        obj["MeshElem"] = int_array(std::move(el), nt, 5);
    }

    // Triangles: MeshSurf (JMesh's flexible container, M x (K + P)), K = 3 node
    // indices (1-based), plus the inner / outer labels (P = 2) when present.
    // (JMesh has no plain "MeshTri"; MeshTri3 is a fixed M x 3.)
    if (mesh.isTri()) {
        const int64_t ntri = mesh.numTris();
        const int tcols = mesh.hasTriLabels() ? 5 : 3;
        std::vector<int32_t> tri(static_cast<size_t>(ntri) * tcols);

        for (int64_t t = 0; t < ntri; ++t) {
            for (int c = 0; c < 3; ++c) {
                tri[static_cast<size_t>(t) * tcols + c] = mesh.tris[static_cast<size_t>(t) * 3 + c] + 1;
            }

            if (mesh.hasTriLabels()) {
                tri[static_cast<size_t>(t) * tcols + 3] = mesh.tri_labels[static_cast<size_t>(t) * 2 + 0];
                tri[static_cast<size_t>(t) * tcols + 4] = mesh.tri_labels[static_cast<size_t>(t) * 2 + 1];
            }
        }

        obj["MeshSurf"] = int_array(std::move(tri), ntri, tcols);
    }

    // Quads: MeshSurf, M x (4 [+2]) int32, 1-based indices, optional material pair
    // (never with triangles in one file).
    if (!mesh.isTet() && !mesh.isTri() && mesh.numQuads() > 0) {
        const int64_t nquad = mesh.numQuads();
        const int cols = mesh.hasLabels() ? 6 : 4;
        std::vector<int32_t> surf(static_cast<size_t>(nquad) * cols);

        for (int64_t q = 0; q < nquad; ++q) {
            for (int c = 0; c < 4; ++c) {
                surf[static_cast<size_t>(q) * cols + c] = mesh.quads[static_cast<size_t>(q) * 4 + c] + 1;  // 1-based
            }

            if (mesh.hasLabels()) {
                surf[static_cast<size_t>(q) * cols + 4] = mesh.quad_labels[static_cast<size_t>(q) * 2 + 0];
                surf[static_cast<size_t>(q) * cols + 5] = mesh.quad_labels[static_cast<size_t>(q) * 2 + 1];
            }
        }

        obj["MeshSurf"] = int_array(std::move(surf), nquad, cols);
    }

    if (!bare && static_cast<int64_t>(mesh.node_labels.size()) == nnode) {
        obj["NodeLabel"] = int_array(mesh.node_labels, nnode, 1);
    }

    if (!bare && static_cast<int64_t>(mesh.node_types.size()) == nnode) {
        obj["NodeType"] = int_array(mesh.node_types, nnode, 1);
    }

    if (!bare && static_cast<int64_t>(mesh.node_partners.size()) == 3 * nnode) {
        obj["NodePartner"] = int_array(mesh.node_partners, nnode, 3);
    }

    // the named surfaces, as JGIFTI's (neurojson.org/jgifti) multiple surfaces: GIFTIHeader,
    // and GIFTIData.<name> = {MeshVertex3: {_DataInfo_, Data, Properties}, MeshTri3: {Data}}
    if (!mesh.surfaces.empty()) {
        jdata gd = jdata::object();

        for (const Mesh::NamedSurface& ns : mesh.surfaces) {
            const int64_t nv = static_cast<int64_t>(ns.nodes.size() / 3), nf = static_cast<int64_t>(ns.tris.size() / 3);
            std::vector<int32_t> tri(ns.tris);

            for (int32_t& v : tri) {
                ++v;
            }

            jdata md = jdata::object(), props = jdata::object();

            for (const auto& kv : ns.meta) {
                md[kv.first] = kv.second;
            }

            for (const auto& kv : ns.values) {
                props[kv.first] = nd_view(kv.second, { nv });
            }

            jdata vert = jdata::object(), face = jdata::object();
            vert["_DataInfo_"] = jdata::object({ { "MetaData", md } });
            vert["Data"] = nd_view(ns.nodes, { nv, 3 });
            vert["Properties"] = std::move(props);
            face["Data"] = ns.tri_link.empty() ? int_array(std::move(tri), nf, 3) : jdata::object({ { "_DataLink_", ns.tri_link } });
            gd[ns.name] = jdata::object({ { "MeshVertex3", std::move(vert) }, { "MeshTri3", std::move(face) } });
        }

        obj["GIFTIHeader"] = jdata::object({ { "Version", "1.0" }, { "MetaData", jdata::object({ { "LengthUnit", "mm" } }) } });
        obj["GIFTIData"] = std::move(gd);
    }

    return obj;
}

std::vector<std::string>& jmesh_flags() {
    static std::vector<std::string> flags;
    return flags;
}

jdata data_info() {
    jdata d = jdata::object({
        { "JMeshVersion", "0.5" },
        { "Comment", "generated by v2mesh" }
    });

    if (!jmesh_flags().empty()) {
        d["CommandFlags"] = jdata::list(jmesh_flags());
    }

    return d;
}

}  // namespace

void set_jmesh_flags(const std::vector<std::string>& flags) {
    jmesh_flags() = flags;
}

void write_jmesh(const std::string& path, const Mesh& mesh, bool binary) {
    jdata root = jdata::object();
    root["_DataInfo_"] = data_info();
    const jdata m = mesh_to_json(mesh);

    for (const auto& kv : m.members()) {   // MeshNode + MeshElem / MeshSurf + node attributes
        root[kv.first] = kv.second;
    }

    write_root(path, root, binary);
}

bool write_jmesh_auto(const std::string& path, const Mesh& mesh) {
    bool binary = path.size() >= 5 && path.compare(path.size() - 5, 5, ".bmsh") == 0;
    write_jmesh(path, mesh, binary);
    return binary;
}

void write_jmesh_shells(const std::string& path,
                        const std::vector<std::pair<std::string, Mesh>>& shells,
                        bool binary) {
    jdata root = jdata::object();
    root["_DataInfo_"] = data_info();

    // Each shell mesh is stored under a JSON key named by its tissue, e.g.
    //   { "scalp": {MeshNode, MeshSurf}, "skull": {MeshNode, MeshSurf}, ... }
    for (const auto& kv : shells) {
        root[kv.first] = mesh_to_json(kv.second);
    }

    write_root(path, root, binary);
}

bool write_jmesh_shells_auto(const std::string& path,
                             const std::vector<std::pair<std::string, Mesh>>& shells) {
    bool binary = path.size() >= 5 && path.compare(path.size() - 5, 5, ".bmsh") == 0;
    write_jmesh_shells(path, shells, binary);
    return binary;
}

}  // namespace tn
