/***************************************************************************//**
**  \mainpage siamize - native C++/ONNX port of SIAM v0.3 brain segmentation
**
**  \author    Qianqian Fang <q.fang at neu.edu>
**  \copyright Qianqian Fang, 2026
**
**  \section sref Reference:
**  \li \c (\b Valabregue2026) Romain Valabregue, Ikram Khemir, Eric Bardinet,
**         Francois Rousseau, Guillaume Auzias, Reuben Dorent, "SIAM: Head and
**         Brain MRI Segmentation from Few High-Quality Templates via Synthetic
**         Training," arXiv:2605.02737 (2026).
**         <a href="https://arxiv.org/abs/2605.02737">arxiv.org/abs/2605.02737</a>
**  \li \c (\b JGIFTI) The JGIFTI specification, Q. Fang, NeuroJSON project.
**         Defines the LabelTable schema attached at
**         NIFTIHeader._DataInfo_.LabelTable for labelmap output.
**         <a href="https://github.com/NeuroJSON/jgifti">https://github.com/NeuroJSON/jgifti</a>
**  \li \c (\b JNIfTI) The JNIfTI specification, Q. Fang, NeuroJSON project.
**         <a href="https://neurojson.org/jnifti">https://neurojson.org/jnifti</a>
**  \li \c (\b JData) The JData specification, Q. Fang, NeuroJSON project.
**         <a href="https://neurojson.org/jdata">https://neurojson.org/jdata</a>
**  \li \c (\b BJData) The Binary JData specification, Q. Fang, NeuroJSON project.
**         <a href="https://neurojson.org/bjdata">https://neurojson.org/bjdata</a>
**
**  \section slicense License
**          Apache License 2.0, see LICENSE for details
*******************************************************************************/

/***************************************************************************//**
\file    jnifti_io.cpp
\brief   JNIfTI (.jnii / .bnii) container reader / writer implementation

This translation unit implements siamize's JNIfTI I/O path (C++11 here:
v2mesh reuses it, without siamize's quantized TPMs and DK tables). It mirrors
the NIfTI-1 functionality in nifti_io.cpp but emits / consumes JNIfTI
containers per https://neurojson.org/jnifti -- JData-annotated JSON
(.jnii, text) or BJData (.bnii, binary JSON). Parsing, writing, the JData
annotations and the codecs are jdai's (third_party/jdai/jdai.hpp, a single header;
https://github.com/NeuroJSON/jdai): the voxel data are stored as a JData
annotated array, compressed by the --jdata settings (jdai_opt.h): label maps
with slabelac by default, TPMs with zlib (optionally byte-shuffled).

The reader accepts every form jdai decodes (any codec it has, byte shuffle,
chunked arrays, uncompressed _ArrayData_, nested numeric lists) and the dtype
variety real-world NIfTI volumes carry (uint8 / int8 / int16 / uint16 / int32 /
uint32 / int64 / uint64 / float32 / float64), and converts to a column-major
(NIfTI X-fastest) float32 volume, which copy_reorient_to_canonical() then
turns into the (Z, Y, X) RAS layout the rest of siamize expects. The writer
hands jdai the volume as a column-major (X-fastest) N-D array; jdai stores it
in the default row-major (last-dim-fastest) order with its logical
_ArraySize_, as jsonlab's jdataencode does.
*******************************************************************************/

#include "jnifti_io.h"
#include "orient.h"
#include "siam.h"

#include "jdai_opt.h"   // jdai (JSON / BJData / JData / codecs) and the --jdata settings

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace siam {

using neurojson::jdata;

namespace {

/*******************************************************************************/
/*! \fn    template <typename T> jdai::DType dtype_of()
    \brief The jdai element type of a C++ scalar type (the writer's types)
*/
template <typename T> jdai::DType dtype_of();
template <> jdai::DType dtype_of<uint8_t>()  {
    return jdai::DType::UInt8;
}
template <> jdai::DType dtype_of<float>()    {
    return jdai::DType::Single;
}

/*******************************************************************************/
/*! \fn    template <typename T> jdata volume_array(std::vector<T>&& v, const std::vector<int64_t>& shape)
    \brief An N-D array value of a column-major (X-fastest) volume buffer

    \param  v      the voxels, length prod(shape), NIfTI order (first axis fastest)
    \param  shape  N-D shape (X, Y, Z[, C])
*/
template <typename T>
jdata volume_array(const std::vector<T>& v, const std::vector<int64_t>& shape) {
    std::vector<std::uint64_t> dims(shape.begin(), shape.end());
    jdai::NDArray a = jdai::NDArray::make(dtype_of<T>(), dims, jdai::Order::ColMajor);
    std::memcpy(a.mutable_bytes(), v.data(), v.size() * sizeof(T));
    return jdata(std::move(a));
}


/*******************************************************************************/
/*! \fn    jdata build_label_table(ClassSet class_set, int num_classes)
    \brief Build a JGIFTI-style LabelTable for the labelmap output

    Constructs the per-class anatomical dictionary that goes into
    `NIFTIHeader._DataInfo_.LabelTable`. Follows the JGIFTI
    specification's object form (keyed by stringified integer label
    IDs) -- see
    https://github.com/NeuroJSON/jgifti/blob/main/JGIFTI_specification.md

    Each entry carries:
      - "Label": a one-word display token (e.g. "Hippocampus");
      - "Name":  the full anatomical name (e.g. "Cerebellar gray matter");
      - "SIAMLabel": the original (capitalization-normalized) SIAM v0.3
        token from label_siamV03_.json (e.g. "Hippo"), for provenance
        (SIAM presets only);
      - "RGBA":  normalized [0,1] color.

    Two presets are emitted today:

      - SIAM v0.3 (18 classes, when class_set == CUSTOM_N AND
        num_classes == 18): the SIAM tissue dictionary from
        label_siamV03_.json (Background, GM, WM, CSF, CSFv, CerGM,
        Thal, Pal, Put, Caud, Accu, Amyg, Hippo, Dura, Vascular,
        Skull, Head, Anomalies).
      - SPM (6 classes, when class_set == SPM): GM, WM, CSF, Bone,
        Soft, Air in spm12/tpm/TPM.nii channel order (no SIAMLabel).

    For other class sets we return an empty jdata::object() and the
    caller omits LabelTable entirely; viewers will then fall back to
    their default colormap. RGBA components are normalized floats in
    [0, 1]; "background"/"Air" entries use alpha=0 (transparent) per
    the JGIFTI rule for unassigned regions.

    \param  class_set     semantic label set selector
    \param  num_classes   total class count (only used to decide
                          whether to emit SIAM v0.3 names)
    \return  LabelTable JSON object, or empty if the class set is
             unknown
*/
jdata build_label_table(ClassSet class_set, int num_classes) {
    // {label-id -> {"Label": name, "RGBA": [r,g,b,a]}}
    jdata tbl = jdata::object();

    // Label = one-word display token; Name = full anatomical name;
    // SIAMLabel = the original (capitalization-normalized) SIAM v0.3
    // token from label_siamV03_.json, for provenance. siam_label is
    // nullptr for non-SIAM sets (e.g. SPM), which then omit SIAMLabel.
    auto add = [&](int id, const char* label, const char* name,
                   const char* siam_label,
    float r, float g, float b, float a) {
        jdata entry = jdata::object();
        entry["Label"] = label;
        entry["Name"]  = name;

        if (siam_label) {
            entry["SIAMLabel"] = siam_label;
        }

        entry["RGBA"]  = jdata::array({r, g, b, a});   // (a list: small arrays stay uncompressed)
        tbl[std::to_string(id)] = entry;
    };

    if (class_set == ClassSet::SPM) {
        // SPM12 6-class TPM order: GM, WM, CSF, Bone, Soft, Air.
        // Air keeps alpha=0 per JGIFTI "unassigned -> transparent".
        add(0, "GM",   "Gray matter",         nullptr, 0.700f, 0.700f, 0.700f, 1.0f);
        add(1, "WM",   "White matter",        nullptr, 0.950f, 0.950f, 0.950f, 1.0f);
        add(2, "CSF",  "Cerebrospinal fluid", nullptr, 0.000f, 0.600f, 0.900f, 1.0f);
        add(3, "Bone", "Bone",                nullptr, 0.900f, 0.850f, 0.550f, 1.0f);
        add(4, "Soft", "Soft tissue",         nullptr, 0.950f, 0.750f, 0.650f, 1.0f);
        add(5, "Air",  "Air",                 nullptr, 0.000f, 0.000f, 0.000f, 0.0f);
        return tbl;
    }

    if (class_set == ClassSet::CUSTOM_N && num_classes == 18) {
        // SIAM v0.3 anatomical dictionary, from label_siamV03_.json.
        // Background gets alpha=0; deep-gray nuclei get warm hues to
        // visually separate from cortical GM; CSF / CSFv get blue
        // variants; skull/head get bone/flesh tones; anomalies get
        // magenta for high-visibility QC.
        //   id  Label         Name                               SIAMLabel
        add( 0, "Background",  "Background",                       "Background", 0.000f, 0.000f, 0.000f, 0.0f);
        add( 1, "GM",          "Cerebral gray matter",             "GM",         0.700f, 0.700f, 0.700f, 1.0f);
        add( 2, "WM",          "Cerebral white matter",            "WM",         0.950f, 0.950f, 0.950f, 1.0f);
        add( 3, "CSF",         "Cerebrospinal fluid",              "CSF",        0.000f, 0.600f, 0.900f, 1.0f);
        add( 4, "CSFv",        "Ventricular cerebrospinal fluid",  "CSFv",       0.000f, 0.300f, 0.700f, 1.0f);
        add( 5, "CerebellumGM", "Cerebellar gray matter",          "CerGM",      0.550f, 0.550f, 0.550f, 1.0f);
        add( 6, "Thalamus",    "Thalamus",                         "Thal",       0.800f, 0.400f, 0.300f, 1.0f);
        add( 7, "Pallidum",    "Globus pallidus",                  "Pal",        0.950f, 0.600f, 0.100f, 1.0f);
        add( 8, "Putamen",     "Putamen",                          "Put",        0.700f, 0.200f, 0.200f, 1.0f);
        add( 9, "Caudate",     "Caudate nucleus",                  "Caud",       0.950f, 0.850f, 0.200f, 1.0f);
        add(10, "Accumbens",   "Nucleus accumbens",                "Accu",       0.550f, 0.350f, 0.200f, 1.0f);
        add(11, "Amygdala",    "Amygdala",                         "Amyg",       0.450f, 0.850f, 0.450f, 1.0f);
        add(12, "Hippocampus", "Hippocampus",                      "Hippo",      0.150f, 0.550f, 0.200f, 1.0f);
        add(13, "Dura",        "Dura mater",                       "Dura",       0.700f, 0.600f, 0.400f, 1.0f);
        add(14, "Vascular",    "Blood vessels",                    "Vascular",   0.800f, 0.050f, 0.050f, 1.0f);
        add(15, "Skull",       "Skull",                            "Skull",      0.900f, 0.850f, 0.550f, 1.0f);
        add(16, "Head",        "Extracranial soft tissue",         "Head",       0.950f, 0.750f, 0.650f, 1.0f);
        add(17, "Anomalies",   "Anomalies",                        "Anomalies",  1.000f, 0.000f, 1.000f, 1.0f);
        return tbl;
    }

    // Unknown class set / count -> caller omits LabelTable.
    return jdata::object();
}

/*******************************************************************************/
/*! \fn    jdata build_header(const NiftiImage& src, const std::vector<int64_t>& dim, bool binary)
    \brief Build the JNIfTI `NIFTIHeader` sub-object for the output file

    Carries the input image's affine and voxel size into the output
    header so downstream readers see the same spatial metadata the
    original NIfTI carried. Affine is a 3x4 matrix: a nested list in
    .jnii, a 2-D typed array in .bnii (the forms jsonlab writes; the
    reader also accepts the JData annotated form).

    \param  src  source NiftiImage (provides affine_orig)
    \param  dim  output volume shape (3D for labelmaps, 4D for TPM)
    \param  binary  for a .bnii file
    \return      a NIFTIHeader object
*/
jdata build_header(const NiftiImage& src, const std::vector<int64_t>& dim, bool binary) {
    jdata h = jdata::object();
    h["NIIHeaderSize"] = 348;
    h["Dim"]           = jdata::list(dim);

    // a 3x4 matrix: nested lists in JSON, one 2-D typed array in BJData (as jsonlab
    // writes them; jsonlab 2.9.8 reads a BJData list of typed rows back transposed)
    if (binary) {
        jdai::NDArray aff = jdai::NDArray::make(jdai::DType::Double, {3, 4});

        for (int k = 0; k < 12; ++k) {
            aff.mutable_data<double>()[k] = src.affine_orig[k];
        }

        h["Affine"] = jdata(std::move(aff));
    } else {
        jdata aff = jdata::array();

        for (int r = 0; r < 3; ++r) {
            jdata row = jdata::array();

            for (int c = 0; c < 4; ++c) {
                row.push_back(static_cast<double>(src.affine_orig[r * 4 + c]));
            }

            aff.push_back(row);
        }

        h["Affine"] = aff;
    }

    auto col_norm = [&](int c) {
        const auto& A = src.affine_orig;
        return std::sqrt(A[0 * 4 + c] * A[0 * 4 + c]
                         + A[1 * 4 + c] * A[1 * 4 + c]
                         + A[2 * 4 + c] * A[2 * 4 + c]);
    };
    h["VoxelSize"] = jdata::array({
        static_cast<float>(col_norm(0)),
        static_cast<float>(col_norm(1)),
        static_cast<float>(col_norm(2))
    });
    h["DataType"] = (dim.size() == 4) ? std::string("single") : std::string("uint8");
    h["BitDepth"] = (dim.size() == 4) ? 32 : 8;
    return h;
}

/*******************************************************************************/
/*! \fn    void write_jnifti_root(const std::string& path, const jdata& j, bool binary,
                                  const std::string& zip, int shuffle)
    \brief Write the root object: compact JSON text (.jnii, base64 payloads) or BJData (.bnii)

    \param  zip      the codec of the voxel data unless --jdata zip= names one
    \param  shuffle  the byte shuffle unless --jdata shuffle= sets one (0: none, -1: by element size)
*/
void write_jnifti_root(const std::string& path, const jdata& j, bool binary,
                       const std::string& zip, int shuffle) {
    jdai::SaveOptions o = jdopt::save_options(zip, shuffle);
    o.format = binary ? jdai::Format::BJData : jdai::Format::JSON;

    try {
        jdai::save(path, j, o);
    } catch (const std::exception& e) {
        throw std::runtime_error("failed to write " + path + ": " + e.what());
    }
}

/*******************************************************************************/
/*! \fn    std::array<float, 16> affine_field(const jdata& A)
    \brief Decode a `NIFTIHeader.Affine` value into a 4x4 row-major matrix

    JNIfTI files written by different tools encode the affine as a nested
    list `[[r0c0..r0c3], [r1...], [r2...]]` (jsonlab's text path, siamize)
    or as a JData annotated matrix (jsonlab's BJData path); jdai decodes the
    latter (and, as the file is read with numeric_arrays, the former too) to
    an N-D array. Missing rows (a 3x4 affine) are interpreted as having an
    implicit `[0, 0, 0, 1]` bottom row.

    \param  A  the `Affine` member
    \return    the affine as a 16-element row-major std::array
*/
std::array<float, 16> affine_field(const jdata& A) {
    std::array<float, 16> a{};
    a[0] = a[5] = a[10] = a[15] = 1.0f;

    if (A.is_ndarray()) {
        const jdai::NDArray m = A.nd().to_order(jdai::Order::RowMajor);

        if (m.dims.size() != 2 || (m.dims[0] != 3 && m.dims[0] != 4) || m.dims[1] != 4 || m.complex) {
            throw std::runtime_error("NIFTIHeader.Affine must be a 3x4 or 4x4 matrix");
        }

        for (std::uint64_t k = 0; k < m.numel(); ++k) {
            a[k] = static_cast<float>(m.get(k));
        }

        return a;
    }

    if (!A.is_array() || (A.size() != 3 && A.size() != 4)) {
        throw std::runtime_error(
            "NIFTIHeader.Affine must be a 3x4 or 4x4 nested list or a JData annotated matrix");
    }

    for (size_t r = 0; r < A.size(); ++r) {
        const jdata& row = A[r];

        if (row.is_ndarray() && row.nd().numel() == 4) {
            for (size_t c = 0; c < 4; ++c) {
                a[r * 4 + c] = static_cast<float>(row.nd().get(c));
            }

            continue;
        }

        if (!row.is_array() || row.size() != 4) {
            throw std::runtime_error("NIFTIHeader.Affine row must be length-4 array");
        }

        for (size_t c = 0; c < 4; ++c) {
            a[r * 4 + c] = row[c].get<float>();
        }
    }

    return a;
}

/* the numbers of a list (nested lists flattened) or of an N-D array, in row-major order */
std::vector<double> numbers(const jdata& v) {
    std::vector<double> out;

    if (v.is_ndarray()) {
        const jdai::NDArray a = v.nd().to_order(jdai::Order::RowMajor);

        for (std::uint64_t k = 0; k < a.numel(); ++k) {
            out.push_back(a.get(k));
        }
    } else if (v.is_array()) {
        for (const jdata& e : v) {
            const std::vector<double> sub = numbers(e);
            out.insert(out.end(), sub.begin(), sub.end());
        }
    } else if (v.is_number()) {
        out.push_back(v.as_double());
    }

    return out;
}

/* a header member that is a NIfTI xform code (QForm / SForm): a number, or a
   name ("scanner_anat", ...); 0 when absent, empty or "unknown" */
int form_code(const jdata& h, const char* key) {
    const jdata* p = h.find(key);

    if (!p) {
        return 0;
    }

    const jdata& v = *p;

    if (v.is_number()) {
        return v.get<int>();
    }

    if (v.is_string()) {
        const std::string s = v.get<std::string>();

        if (s.empty() || s == "unknown" || s == "0") {
            return 0;
        }

        try {
            return std::stoi(s);
        } catch (...) {
            return 1;   // (a named space)
        }
    }

    return 0;
}

double det3(const std::array<float, 16>& a) {
    return static_cast<double>(a[0]) * (static_cast<double>(a[5]) * a[10] - static_cast<double>(a[6]) * a[9]) -
           static_cast<double>(a[1]) * (static_cast<double>(a[4]) * a[10] - static_cast<double>(a[6]) * a[8]) +
           static_cast<double>(a[2]) * (static_cast<double>(a[4]) * a[9] - static_cast<double>(a[5]) * a[8]);
}

/*******************************************************************************/
/*! \fn    std::array<float, 16> extract_affine(const jdata& nii_header)
    \brief Choose the JNIfTI header's affine, in NIfTI's order of priority

    `Affine` when it is a proper (non-singular) matrix -- a converter from
    a header without an sform (Analyze 7.5; jsonlab's savejnifti) writes it
    as zeros, which would make every voxel 0 mm --, else the qform
    quaternion (`Quatern`, `QuaternOffset`, `NIIQfac_`) when `QForm` > 0,
    else the axis letters of `Orientation` ({x: "r", y: "a", z: "s"}: the
    direction each voxel axis points) with `VoxelSize`, else `VoxelSize`
    alone (an unrotated grid).

    \param  nii_header  the parsed `NIFTIHeader` JSON object
    \return             the affine as a 16-element row-major std::array
*/
std::array<float, 16> extract_affine(const jdata& nii_header) {
    if (!nii_header.is_object()) {
        throw std::runtime_error("NIFTIHeader must be an object");
    }

    float vs[3] = { 1.0f, 1.0f, 1.0f };

    if (const jdata* v = nii_header.find("VoxelSize")) {   // (a list, or an N-D array as decoded)
        const std::vector<double> e = numbers(*v);

        for (size_t k = 0; k < 3 && k < e.size(); ++k)
            if (e[k] > 0) {
                vs[k] = static_cast<float>(e[k]);
            }
    }

    if (nii_header.contains("Affine")) {
        const std::array<float, 16> a = affine_field(nii_header["Affine"]);
        const double d = det3(a);

        if (std::isfinite(d) && std::fabs(d) > 1e-12) {
            return a;
        }
    }

    std::array<float, 16> m{};

    if (form_code(nii_header, "QForm") > 0 && nii_header.contains("Quatern") && nii_header["Quatern"].is_object()) {
        const jdata& q = nii_header["Quatern"];
        const jdata o = nii_header.contains("QuaternOffset") ? nii_header["QuaternOffset"] : jdata::object();
        auto num = [](const jdata & j, const char* k) {
            return j.is_object() && j.contains(k) && j[k].is_number() ? j[k].get<float>() : 0.0f;
        };
        const float qfac = nii_header.contains("NIIQfac_") && nii_header["NIIQfac_"].is_number() &&
                           nii_header["NIIQfac_"].get<float>() < 0 ? -1.0f : 1.0f;
        quatern_to_mat44(num(q, "b"), num(q, "c"), num(q, "d"), num(o, "x"), num(o, "y"), num(o, "z"), vs[0], vs[1], vs[2],
                         qfac, m);
        return m;
    }

    m[15] = 1.0f;

    if (nii_header.contains("Orientation") && nii_header["Orientation"].is_object()) {
        const jdata& o = nii_header["Orientation"];
        int axis[3] = { -1, -1, -1 }, sign[3] = { 1, 1, 1 };
        bool ok = true, used[3] = { false, false, false };
        const char* keys[3] = { "x", "y", "z" };

        for (int k = 0; k < 3 && ok; ++k) {
            ok = o.contains(keys[k]) && o[keys[k]].is_string() && !o[keys[k]].get<std::string>().empty();

            if (!ok) {
                break;
            }

            switch (std::tolower(static_cast<unsigned char>(o[keys[k]].get<std::string>()[0]))) {
                case 'r':
                    axis[k] = 0;
                    break;

                case 'l':
                    axis[k] = 0;
                    sign[k] = -1;
                    break;

                case 'a':
                    axis[k] = 1;
                    break;

                case 'p':
                    axis[k] = 1;
                    sign[k] = -1;
                    break;

                case 's':
                    axis[k] = 2;
                    break;

                case 'i':
                    axis[k] = 2;
                    sign[k] = -1;
                    break;

                default:
                    ok = false;
            }

            ok = ok && !used[axis[k]];

            if (ok) {
                used[axis[k]] = true;
            }
        }

        if (ok) {
            for (int k = 0; k < 3; ++k) {
                m[static_cast<size_t>(axis[k] * 4 + k)] = static_cast<float>(sign[k]) * vs[k];
            }

            return m;
        }
    }

    m[0] = vs[0];
    m[5] = vs[1];
    m[10] = vs[2];
    return m;
}


/*******************************************************************************/
/*! \fn    template <typename SrcT> void to_float(const jdai::NDArray& a, std::vector<float>& out)
    \brief The elements of an array, in its memory order, as float32
*/
template <typename SrcT>
void to_float(const jdai::NDArray& a, std::vector<float>& out) {
    const SrcT* src = a.data<SrcT>();
    const int64_t n = static_cast<int64_t>(a.numel());
    out.resize(static_cast<size_t>(n));

    #pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < n; ++i) {
        out[i] = static_cast<float>(src[i]);
    }
}

/*******************************************************************************/
/*! \fn    std::vector<float> nifti_data_col_major(const jdata& nd, std::vector<int64_t>& shape)
    \brief `NIFTIData`, decoded by jdai, as a column-major (X-fastest) float32 buffer

    \param  nd     the decoded `NIFTIData` (an N-D array)
    \param  shape  output: the N-D shape (_ArraySize_)
*/
std::vector<float> nifti_data_col_major(const jdata& nd, std::vector<int64_t>& shape) {
    if (!nd.is_ndarray()) {
        throw std::runtime_error(
            "NIFTIData must be a JData annotated array (or a numeric nested list); got a "
            + std::string(nd.type_name()));
    }

    const jdai::NDArray a = nd.nd().to_order(jdai::Order::ColMajor);

    if (a.complex) {
        throw std::runtime_error("complex NIFTIData is not supported");
    }

    shape.assign(a.dims.begin(), a.dims.end());
    std::vector<float> out;

    switch (a.dtype) {
        case jdai::DType::UInt8:
        case jdai::DType::Bool:
        case jdai::DType::Byte:
        case jdai::DType::Char:
            to_float<uint8_t>(a, out);
            break;

        case jdai::DType::Int8:
            to_float<int8_t>(a, out);
            break;

        case jdai::DType::Int16:
            to_float<int16_t>(a, out);
            break;

        case jdai::DType::UInt16:
            to_float<uint16_t>(a, out);
            break;

        case jdai::DType::Int32:
            to_float<int32_t>(a, out);
            break;

        case jdai::DType::UInt32:
            to_float<uint32_t>(a, out);
            break;

        case jdai::DType::Int64:
            to_float<int64_t>(a, out);
            break;

        case jdai::DType::UInt64:
            to_float<uint64_t>(a, out);
            break;

        case jdai::DType::Single:
            to_float<float>(a, out);
            break;

        case jdai::DType::Double:
            to_float<double>(a, out);
            break;

        default:
            throw std::runtime_error(std::string("unsupported _ArrayType_ in JNIfTI input: ")
                                     + jdai::dtype_name(a.dtype));
    }

    return out;
}

}  // anonymous namespace

/*******************************************************************************/
/*! \fn    void save_jnifti_labels(const std::string& path,
                                   const NiftiImage& src,
                                   const uint8_t* labels_zyx,
                                   const std::string& format)
    \brief Save a 3D uint8 labelmap as a JNIfTI container

    Reorients the canonical (Z, Y, X) labelmap back to the input
    file's native voxel axis order via copy_reorient_from_canonical,
    builds the NIFTIHeader/NIFTIData root, and writes it as either
    text JSON (.jnii) or BJData binary (.bnii); the labels are
    compressed with slabelac unless --jdata zip= names another codec.

    \param  path        destination file path
    \param  src         input NiftiImage providing affine + axis order
    \param  labels_zyx  canonical (Z, Y, X) labelmap, length cZ*cY*cX bytes
    \param  format      "jnii" (text JSON) or "bnii" (BJData binary)
*/
void save_jnifti_labels(const std::string& path,
                        const NiftiImage& src,
                        const uint8_t* labels_zyx,
                        const std::string& format,
                        ClassSet class_set,
                        int num_classes) {
    bool binary = (format == "bnii");

    if (format != "jnii" && format != "bnii") {
        throw std::runtime_error(
            "save_jnifti_labels: format must be 'jnii' or 'bnii' (got '"
            + format + "')");
    }

    const int64_t X = src.shape_orig[0];
    const int64_t Y = src.shape_orig[1];
    const int64_t Z = src.shape_orig[2];
    std::array<int, 3> dst{}, sgn{};

    for (int i = 0; i < 3; ++i) {
        dst[i] = src.perm_canon_to_orig[i];
        sgn[i] = src.flip_canon[dst[i]];
    }

    std::vector<uint8_t> data_xyz(static_cast<size_t>(X) * Y * Z, 0);
    copy_reorient_from_canonical<uint8_t, uint8_t>(
        labels_zyx,
        src.volume.shape[0], src.volume.shape[1], src.volume.shape[2],
        X, Y, Z, dst, sgn,
        data_xyz.data());

    jdata root = jdata::object();
    root["NIFTIHeader"] = build_header(src, {X, Y, Z}, binary);

    // Attach JGIFTI-style LabelTable at NIFTIHeader._DataInfo_.LabelTable
    // when the class set is recognized (SIAM v0.3 18-class or SPM 6-class).
    // Viewers that honour the JGIFTI LabelTable spec will then render
    // anatomical names + per-tissue colors instead of a default colormap.
    jdata label_table = build_label_table(class_set, num_classes);

    if (!label_table.empty()) {
        jdata data_info = jdata::object();
        data_info["LabelTable"] = label_table;
        root["NIFTIHeader"]["_DataInfo_"] = data_info;
    }

    root["NIFTIData"] = volume_array<uint8_t>(data_xyz, {X, Y, Z});
    write_jnifti_root(path, root, binary, "slabelac", 0);
}



/*******************************************************************************/
/*! \fn    void save_jnifti_tpm(const std::string& path,
                                const NiftiImage& src,
                                const float* tpm_canon_czyx,
                                int64_t num_classes,
                                const std::string& format)
    \brief Save a 4D float32 tissue probability map as a JNIfTI container

    Same machinery as save_jnifti_labels but for the per-class softmax
    output. The source layout is channel-slowest (C, cZ, cY, cX) in
    canonical orientation; each channel is independently reoriented
    via copy_reorient_from_canonical and interleaved into a
    (X, Y, Z, C) volume before serialization. Compressed with zlib
    unless --jdata zip= names another codec.

    \param  path             destination file path
    \param  src              input NiftiImage whose header is reused
    \param  tpm_canon_czyx   channel-slowest TPM in canonical orientation
    \param  num_classes      number of channels (NIfTI dim[4])
    \param  format           "jnii" (text JSON) or "bnii" (BJData binary)
*/
void save_jnifti_tpm(const std::string& path,
                     const NiftiImage& src,
                     const float* tpm_canon_czyx,
                     int64_t num_classes,
                     const std::string& format,
                     ClassSet class_set,
                     bool shuffle) {
    bool binary = (format == "bnii");

    if (format != "jnii" && format != "bnii") {
        throw std::runtime_error(
            "save_jnifti_tpm: format must be 'jnii' or 'bnii' (got '"
            + format + "')");
    }

    const int64_t X = src.shape_orig[0];
    const int64_t Y = src.shape_orig[1];
    const int64_t Z = src.shape_orig[2];
    const int64_t cZ = src.volume.shape[0];
    const int64_t cY = src.volume.shape[1];
    const int64_t cX = src.volume.shape[2];
    const int64_t per_channel = X * Y * Z;
    const int64_t canon_per_channel = cZ * cY * cX;

    std::array<int, 3> dst{}, sgn{};

    for (int i = 0; i < 3; ++i) {
        dst[i] = src.perm_canon_to_orig[i];
        sgn[i] = src.flip_canon[dst[i]];
    }

    std::vector<float> data_xyzc(static_cast<size_t>(per_channel * num_classes), 0.0f);

    for (int64_t c = 0; c < num_classes; ++c) {
        copy_reorient_from_canonical<float, float>(
            tpm_canon_czyx + c * canon_per_channel,
            cZ, cY, cX,
            X, Y, Z, dst, sgn,
            data_xyzc.data() + c * per_channel);
    }

    jdata root = jdata::object();
    root["NIFTIHeader"] = build_header(src, {X, Y, Z, num_classes}, binary);

    // Attach JGIFTI-style LabelTable for the 4D TPM as well: each
    // channel of the (X, Y, Z, C) volume corresponds to one entry in
    // the table. The integer key matches the channel index. Same two
    // presets as the labelmap path -- SIAM v0.3 18-channel default
    // and SPM 6-channel for class_set==SPM.
    jdata label_table = build_label_table(class_set,
                                          static_cast<int>(num_classes));

    if (!label_table.empty()) {
        jdata data_info = jdata::object();
        data_info["LabelTable"] = label_table;
        root["NIFTIHeader"]["_DataInfo_"] = data_info;
    }

    const std::vector<int64_t> shape{X, Y, Z, num_classes};
    // --shuffle: JData _ArrayShuffle_ by the element size (per-byte plane regrouping,
    // ~1.5-2.5x smaller float32 TPMs: sign/exponent bytes form long runs). Off by
    // default for readers that do not yet understand _ArrayShuffle_ (jsonlab 2.9.8).
    const int sh = shuffle ? -1 : 0;

    root["NIFTIData"] = volume_array<float>(data_xyzc, shape);
    write_jnifti_root(path, root, binary, "zlib", sh);
}


/*******************************************************************************/
/*! \fn    NiftiImage load_jnifti_ras(const std::string& path)
    \brief Load a JNIfTI file (.jnii or .bnii) into a canonical NiftiImage

    Pipeline: read and decode the file (jdai: JSON or BJData by the
    extension, else by the bytes; the JData annotations decoded) ->
    extract affine from `NIFTIHeader.Affine` -> `NIFTIData` as a
    column-major float32 buffer -> compute axis permutation to RAS via
    axes_to_canonical -> copy into canonical (Z, Y, X) order via
    copy_reorient_to_canonical -> compute canonical affine + zooms.

    The returned NiftiImage is bit-compatible with what load_nifti_ras()
    produces, so the downstream pipeline does not need to know which
    container fed it.

    \param  path  source file path (.jnii or .bnii, case-insensitive)
    \return       canonical NiftiImage in (Z, Y, X) RAS orientation
*/
NiftiImage load_jnifti_ras(const std::string& path) {
    jdai::LoadOptions lo;
    lo.json.numeric_arrays = true;   // (nested numeric lists: N-D arrays, as annotated ones decode)
    jdopt::apply_threads();
    jdata root;

    try {
        root = jdai::load(path, lo);
    } catch (const std::exception& e) {
        throw std::runtime_error("failed to read JNIfTI file " + path + ": " + e.what());
    }

    const jdata* hdr = root.is_object() ? root.find("NIFTIHeader") : nullptr;
    const jdata* data = root.is_object() ? root.find("NIFTIData") : nullptr;

    if (!hdr || !data) {
        throw std::runtime_error(
            "JNIfTI file must have NIFTIHeader and NIFTIData top-level fields");
    }

    auto affine = extract_affine(*hdr);

    std::vector<int64_t> shape;
    std::vector<float> col_f = nifti_data_col_major(*data, shape);

    if (shape.size() != 3) {
        throw std::runtime_error(
            "siamize JNIfTI input must be a 3D scalar volume (got rank "
            + std::to_string(shape.size()) + ")");
    }

    const int64_t X = shape[0];
    const int64_t Y = shape[1];
    const int64_t Z = shape[2];

    NiftiImage out;
    out.affine_orig = affine;
    out.shape_orig  = {X, Y, Z};

    std::array<int, 3> dst{}, sgn{};
    axes_to_canonical(affine, dst, sgn);
    copy_reorient_to_canonical<float>(col_f.data(), X, Y, Z, dst, sgn, out.volume);
    out.affine_canon = canonicalize_affine(affine, dst, sgn, {X, Y, Z});

    // perm_canon_to_orig[i] = the canonical axis input axis i went to (siam.h),
    // i.e. dst[i] itself -- as load_nifti_ras stores it, and as the writers read
    // it back (dst[i] = perm_canon_to_orig[i]). (Stored inverted, it is only
    // right when the permutation is its own inverse: an axial scan, or two axes
    // swapped; a 3-cycle -- a sagittal PSL scan -- was written back on the
    // wrong axes: the labels doubled / shifted against the input.)
    for (int i = 0; i < 3; ++i) {
        out.perm_canon_to_orig[i] = dst[i];
    }

    for (int i = 0; i < 3; ++i) {
        out.flip_canon[dst[i]] = sgn[i];
    }

    // Voxel size (X, Y, Z) in canonical: column norms of the canonical affine.
    auto col_norm = [&](int c) {
        const auto& A = out.affine_canon;
        return std::sqrt(A[0 * 4 + c] * A[0 * 4 + c]
                         + A[1 * 4 + c] * A[1 * 4 + c]
                         + A[2 * 4 + c] * A[2 * 4 + c]);
    };
    out.zooms_canon = {
        static_cast<float>(col_norm(0)),
        static_cast<float>(col_norm(1)),
        static_cast<float>(col_norm(2))
    };

    return out;
}

}  // namespace siam
