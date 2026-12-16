<div align="center">

# mesh-2-hair
### Convert Single-Mesh `.GLB` Portraits into Production 3D Hair & Facial Hair Grooms on WebGPU

[![GitHub](https://img.shields.io/badge/GitHub-vibegameengine%2Fmesh--2--hair-181717?style=flat-square&logo=github)](https://github.com/vibegameengine/mesh-2-hair)
[![License: MIT](https://img.shields.io/badge/License-MIT-22c55e?style=flat-square)](./LICENSE)
[![WebGPU](https://img.shields.io/badge/Renderer-Three.js_WebGPU_%2B_TSL-f97316?style=flat-square)](#6-webgpu-tsl-anisotropic-shading--chaos--niagara-xpbd-physics)
[![Export](https://img.shields.io/badge/Export-Ogawa_Alembic_.abc_%7C_UE5_MetaHuman_%7C_Blender_4.x-10b981?style=flat-square)](#-production-export-formats)
[![Physics](https://img.shields.io/badge/Physics-FTL--XPBD_Chaos_%2F_Niagara_60Hz-a855f7?style=flat-square)](#6-webgpu-tsl-anisotropic-shading--chaos--niagara-xpbd-physics)
[![TypeScript](https://img.shields.io/badge/TypeScript-Strict_ESM-3178c6?style=flat-square)](#-quick-start)

**Turn any sculpted or AI-generated `.GLB` character bust (Tripo, Meshy, Rodin, ZBrush) with chroma-keyed skin into a watertight reconstructed head and multi-zone 3D strand groom — complete with cranial macro-locks, physiological mustaches & beards, real-time Blender-style Hair Curves sculpting, WebGPU physics, and zero-dependency binary Ogawa `.abc` Alembic export for Unreal Engine 5 / MetaHuman and Blender 4.3+.**

[4-Step Pipeline](#-4-step-visual-grooming-pipeline) •
[Hair Algorithms](#-core-hair-generation--grooming-pipeline) •
[Export Formats](#-production-export-formats) •
[Quick Start](#-quick-start) •
[Headless SDK](#-programmatic-hair-conversion-api) •
[Project Structure](#-project--sub-package-structure) •
[Keymap](#️-blender-style-shortcuts) •
[License](#-license)

</div>

---

## 🎯 Why `mesh-2-hair`?

3D generative models (Tripo, Meshy, Rodin) and rapid character sculpts output characters as **a single baked mesh** where cranial hair, eyebrows, mustaches, and beards are fused directly into the skull and face geometry. Baked hair shells cannot be simulated with strand physics, lack anisotropic hair shading, and leave gaping holes in the head and upper lip if deleted manually.

**`vibegameengine/mesh-2-hair`** solves the entire mesh-to-groom problem directly in the browser on **WebGPU**:

- **Extracts hair & reconstructs missing anatomy**: Separates hair regions via chroma-key skin masking, removes green spill from boundary hair pigments, closes the cranium with a smooth scalp dome, and reconstructs dermal upper-lip/jaw contours beneath bulky sculpted facial hair.
- **Generates anatomical 5-zone strand curves**: Produces distinct **Head Hair**, **Mustache**, **Beard**, **Stubble**, and **Eyebrow** curve groups using geodesic macro-lock decomposition for scalp hair and biometric follicle models for facial hair.
- **Interactive grooming & live physics**: Offers 7 real-time 3D Hair Curves sculpt brushes (`Comb`, `Cut`, `Delete`, `Smooth`, `Pinch`, `Grow/Shrink`, `Puff`) and 60 Hz Chaos/Niagara FTL-XPBD strand physics skinned entirely in a WebGPU vertex shader.
- **Exports directly to game engines & DCCs**: Writes native binary **Ogawa Alembic (`.abc`)** compliant with **Unreal Engine 5 Groom Import Spec v1.5** & **MetaHuman**, plus `.OBJ` polylines, `.JSON` curves, and `.GLB` meshes.

---

## 🎬 4-Step Visual Grooming Pipeline

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="./src/assets/images/pipeline_step1_chromakey_glb_1797258585544.jpg" alt="Step 01 — Chroma-Key GLB Ingestion & Green-Spill Compensation" width="100%" />
      <br />
      <b>01 · Chroma-Key <code>.GLB</code> & Green-Spill Compensation</b><br />
      Drop a <code>.GLB</code> bust where skin/clothing are masked in chroma-key green while hair retains its native texture. Multi-ring UV lookahead, linear alpha-spill unmixing, and geodesic chromaticity inpainting strip green bounce light from hair edges and rebuild a clean, watertight head mannequin.
    </td>
    <td width="50%" valign="top">
      <img src="./src/assets/images/pipeline_step2_semantic_zones_1797258587864.jpg" alt="Step 02 — 5-Zone Anatomical Markup & Root Nodes" width="100%" />
      <br />
      <b>02 · 5-Zone Anatomical Segmentation & Growth Roots (<code>Tab</code>)</b><br />
      Automatic landmark classification segments <b>Head Hair</b>, <b>Mustache</b>, <b>Beard</b>, <b>Stubble</b>, and <b>Eyebrows</b> while enforcing an oral-cavity barrier so follicles never spawn inside the mouth. Refine zones with a symmetric 3D paint brush and interactive root flow markers (<code>G / R / S</code>).
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="./src/assets/images/pipeline_step3_strands_groom_1797258586833.jpg" alt="Step 03 — Macro-Locks, Biometric Facial Hair & 3D Hair Curves Sculpt" width="100%" />
      <br />
      <b>03 · Macro-Locks, Biometric Facial Hair & 3D Curve Sculpting</b><br />
      Geodesic ridge decomposition traces volumetric scalp macro-locks over a shingled FUE under-canopy, while a dedicated facial solver builds row-graded mustaches and beards. Groom strands at 120 Hz using 7 <i>Blender Hair Curves</i> brushes with X-symmetry and head collision.
    </td>
    <td width="50%" valign="top">
      <img src="./src/assets/images/pipeline_step4_physics_export_1797258588464.jpg" alt="Step 04 — WebGPU Chaos / Niagara Physics & Alembic Export" width="100%" />
      <br />
      <b>04 · WebGPU Chaos / Niagara Physics & Binary <code>.abc</code> Export</b><br />
      Test the groom under 60 Hz FTL-XPBD physics with anatomical collision capsules, wind gusts, gravity, and interactive mouse head-dragging. Export multi-group <b>Ogawa Alembic <code>.abc</code></b> straight into Unreal Engine 5 / MetaHuman or Blender 4.3+.
    </td>
  </tr>
</table>

---

## 🔬 Core Hair Generation & Grooming Pipeline

### 1. Chroma-Key Extraction & 3-Stage Green-Spill Compensation (Despill)
Texture atlases on chroma-keyed 3D portraits inevitably bleed green/olive texels onto neighboring hair boundaries via bilinear filtering and baked GI. To guarantee zero green tint on generated 3D strands, `mesh-2-hair` runs a 3-stage despill pipeline:

1. **Multi-Ring UV Lookahead & 7-Point Barycentric Quadrature** (`1_surfaceExtractor.ts`, `2_flowFieldSolver.ts`):
   - Evaluates both pure chroma green and dark olive/chartreuse edge spill in sRGB and linear space.
   - Samples 7 barycentric points per triangle weighted by $(1 - \text{spill})^4$, scanning 4 concentric UV rings (`4..28 px`) around contaminated texels to recover clean interior hair pigment.
2. **Exact Linear Alpha-Spill Unmixing** (`3a_semanticClassifier.ts`):
   - Calibrates the model-specific linear chroma key vector $\mathbf{K} = (K_r, K_g, K_b)$ directly from keyed skin vertices.
   - Solves the linear observation mixture $\mathbf{C}_{\text{obs}} = (1 - \alpha)\,\mathbf{C}_{\text{hair}} + \alpha\,\mathbf{K}$ for contamination factor $\alpha$ and recovers true melanin reflectance $\mathbf{C}_{\text{hair}}$ without darkening blonde, auburn, or brown hair.
3. **5-Pass Geodesic Chromaticity Inpainting + GPU TSL Guard** (`3a_semanticClassifier.ts`, `6_hairShaderMaterial.ts`):
   - Propagates clean interior hair chromaticity across the welded mesh graph out to chroma boundaries while preserving local root occlusion luminance.
   - Paired with a real-time **Green Spill Compensation (`0%–100%`)** slider, **After Keying / Raw GLB** preview toggle, and a GPU `uChromaDespill` TSL shader uniform.

---

### 2. 5-Zone MetaHuman Segmentation & Dermal Skin Reconstruction
- **5 Semantic Groom Groups**: `0: head_hair`, `1: mustache`, `2: beard`, `3: stubble`, `4: eyebrows` — mapped 1:1 to Unreal Engine `groom_group_id` attributes.
- **Oral-Cavity Anatomical Barrier**: Automatically detects the stomion (mouth slit), oral commissures, and vermilion lip borders to prevent stray follicles inside the mouth opening.
- **Dual Cranial & Facial Dermal Reconstruction** (`3_regionSegmenter.ts`):
  - **Scalp Dome + Melanin Under-Cap**: Reconstructs a watertight spherical-Laplacian cranium beneath removed hair shells plus a despilled root-shadowed scalp cap (`underCapGeometry`).
  - **Coupled Dirichlet Facial Dermis ($\Delta \mathbf{p} = 0$)**: Solves a harmonic boundary-value problem anchored to clean cheek, philtrum, and lip skin to deflate protruding sculpted beard/mustache blocks back down to natural upper-lip and mandibular skin before implanting 3D follicles.

---

### 3. Cranial Macro-Locks & FUE Shingled Under-Canopy
- **Geodesic Macro-Lock Decomposition** (`3b_macroLockAnalyzer.ts`): Extracts 3D curvature ridge eigenvectors and 2D Sobel UV texture-streak tensors to cluster sculpted hair masses into coherent macro-lock spines (`Strands → Length → Details`).
- **Volumetric Sub-Strands & Clumping** (`4_strandTracer.ts`): Populates each macro-lock with multi-strand volume, configurable curl/wave frequency, root-to-tip clumping, frizz, and organic tip taper.
- **FUE Dermal Implantation & Shingling**: Submerges follicle roots `1.4 mm` beneath the reconstructed dermis and emerges at acute physiological angles (`15°–38°`), layering strands from crown to nape like natural shingles.

---

### 4. Biometric Facial Hair Solver (`4c_facialHairModel.ts`)
Facial hair follows fundamentally different anatomy than scalp hair and is solved by dedicated physiological models:

| Facial Zone | Anatomical Growth & Layering Model |
| :--- | :--- |
| **Mustache (`mustache`)** | **Row-graded upper-lip physiology**: High follicles beneath the nostrils and nasolabial fold grow short (`38%–55%`), while lower cutaneous rows lengthen progressively into a full multi-layered volumetric curtain with smooth lateral splay from the philtrum (`0° → 36°`), downward gravity arc, vermilion lip clearance, and natural tip micro-dispersion. |
| **Beard (`beard`)** | Mandibular and mentalis projection with progressive downward mass accumulation, jaw-line tangency, and multi-row fullness without flattening into a single sheet. |
| **Stubble (`stubble`)** | Short (`1.5–4 mm`), stiff follicles emerging at steeper dermal angles across transitional cheek and neck zones. |
| **Eyebrows (`eyebrows`)** | Supra-orbital herringbone fan sweep transitioning smoothly from medial upward tilt near the glabella to lateral temporal taper. |

---

### 5. Interactive 3D Hair Curves Sculpt Mode (Blender 4.3+ Workflow)
Real-time **120 Hz** screen-projected 3D curve grooming (`StrandSculptEngine.ts`) with exact segment-length preservation (Follow-The-Leader), cranium/skin collision pushout, X-axis symmetry, and full Undo/Redo snapshots:

- **`Comb`** — Brushes curves smoothly along screen-space stroke vectors while preserving exact strand arc-length.
- **`Cut` (Scissors)** — Physically trims strands intersected by the brush circle and recomputes smooth tip taper.
- **`Delete`** — Shaves entire follicles inside the brush radius to clean up temples, partings, or lip borders.
- **`Smooth`** — Relaxes kinks and aligns local strand flow with neighboring curves.
- **`Pinch`** — Gathers strand tips or mid-shafts toward the brush center to form defined locks.
- **`Grow / Shrink`** — Extends strand length tangentially (`Alt` + drag to shorten).
- **`Puff`** — Lifts collapsed strands away from the scalp/face toward the dermal surface normal for root volume.

---

### 6. WebGPU TSL Anisotropic Shading & Chaos / Niagara XPBD Physics
- **Anisotropic `StylizedHairMaterial` (`three/tsl`)**:
  - Dual-lobe **Kajiya-Kay** cuticular highlights (primary specular shifted toward root + colored secondary glint shifted toward tip).
  - **Marschner TT Backlight Transmission** for physically plausible warm rim glow under studio backlighting.
  - Smooth sculptural proxy-normal transfer (`proxyNormal`), procedural micro-fibrils, root-to-tip melanin gradient, and cavity AO.
- **Zero-Upload GPU Vertex Guide Skinning (`ChaosHairSimulator.ts`)**:
  - A fixed-timestep `60 Hz` **FTL-XPBD** solver simulates guide curves against gravity, turbulent wind gusts, angular root stiffness, head inertia, and anatomical collision capsules (cranium, jaw, neck, chest).
  - Guide displacements pack into a compact `RGBA32F DataTexture`; tens of thousands of rendered hair vertices sample and blend their 2 nearest guides directly inside the WebGPU TSL vertex shader via `textureLoad` — **zero CPU geometry rebuilds per frame**.

---

## 📦 Production Export Formats, Group Filter & Shared UE5 Export Transform

All export formats share two non-destructive export controls in **Step 4** that **never** re-run segmentation or alter the sculpted groom silhouette:
1. **Independent Export Group Filter** (`All Hair`, `Scalp Only`, `Facial Only`, or `Custom` per-zone toggles for `0: head_hair`, `1: mustache`, `2: beard`, `3: stubble`, `4: eyebrows`, plus optional `Mannequin (.GLB)`). For example, **`Scalp Only`** exports `groom_group_id = 0` exclusively — excluding mustache, beard, stubble, eyebrows, and any mannequin mesh.
2. **Shared UE5 Export Transform & Live 3D Export Preview** (`Scale = 1.00×`, `Offset XYZ = 0, 0, 0 cm` by default): calibrates custom characters taller or shorter than the baseline MetaHuman neck/head rig (`Pivot Z = 150 cm`) in a single canonical **UE5 Z-Up (`cm`)** axis frame (`+X` Forward / Nose, `+Y` Right Ear, `+Z` Up / Crown). Applied identically to **render strands (`groom_guide = 0`) and simulation guides (`groom_guide = 1`)** across **Direct `.ABC`** and **Blender → UE5 MetaHuman Bundle (`.JSON` + `.PY`)**, with a live 3D viewport preview showing transformed strands, guide curves, UE5 pivot axes, and real-time `cm` bounding boxes against the stationary baseline mannequin.
3. **Unfitted Placement** (no Target `.GLB` loaded): `MetaHuman scale (approx.)` (default) estimates head size from the face (`faceUnit`) and puts the neck pivot at `Z = 150 cm`, so the groom is **not** in the source mesh's scale or position. `Source mesh` instead inverts the import normalization exactly: curves keep the uploaded `.GLB` units (glTF meters), origin and axes, mapped into UE5 `cm` with the selected **Source Import Axes** (`UE 5.8 GLB (X,Z,Y)` or `X-Forward (Z,-X,Y)`), so a real-scale bust's groom lines up with the skeletal mesh it came from. Every unfitted Curves JSON also records `exportTransform.unfittedFrame`, `baseCmPerNormalizedUnit`, `pivotNormalized` and the full-precision `normalization` block, enough to invert either placement back to source coordinates.

| Format | Target Pipeline & Specification |
| :--- | :--- |
| **Alembic Groom (`.abc`)** | **Zero-dependency native binary Ogawa v1 writer** (`alembicExporter.ts`). Serializes `AbcGeom::ICurves` (`/Groom/Guides` + `/Groom/RenderStrands`) conforming to **Unreal Engine 5 Groom Import Spec v1.5** with per-curve `groom_group_id` (`INT`), `groom_guide` (`INT`), `groom_root_uv` (`FLOAT2` / 2D `[u, v]`), and per-vertex `groom_width` & `groom_color` (including the shared UE5 Export Transform). Drag-and-drop directly into **UE 5.1–5.5+**. |
| **Blender → UE5 MetaHuman Bundle (`.json` + `.py`)** | Exports `mesh2hair.curves.v3` JSON paired with a Blender 3.6 / 4.x+ Python importer (`import_<model>_to_metahuman.py`) that builds native `bpy.data.hair_curves` with the exact same UE5 Export Transform baked into strands and guides, writes `groom_group_id` (`INT`), `groom_guide` (`INT`), `groom_width` (`FLOAT`, in UE5 `cm`), `groom_color` (`FLOAT_COLOR`), and **`groom_root_uv` as 2D `FLOAT2`** on the `CURVE` domain, deselects all scene meshes/mannequins, and exports a curves-only `.abc` matching Direct `.ABC`. *(Note: if a `MESH` is active in Blender when running the script, it assigns `curve_data.surface` and `curve_data.surface_uv_map` as metadata references only — it does **not** snap/reproject 3D root positions onto that mesh or recompute `groom_root_uv` / `surface_uv_coordinate`. Use Blender's `Curves → Snap / Attach Hair Curves to Surface` for Blender surface deformation, or UE5 `GroomBindingAsset` for SkeletalMesh binding.)* |
| **Wavefront Polylines (`.obj`)** | Grouped `v` + `l` curve polylines (`g head_hair`, `g mustache`, `g beard`, `g stubble`, `g eyebrows`) filtered by the active Export Group Filter and transformed by the shared UE5 Export Transform for **Blender 4.x**, Houdini, Maya, and Cinema 4D. |
| **Curves JSON v3 (`.json`)** | Filtered `mesh2hair.curves.v3` document containing 3D control points, 2D `groom_root_uv` (`[u, v]`), scaled physical widths, linear RGB melanin colors, `exportedGroupIds`, and `exportTransform` metadata. |
| **3D Mesh (`.glb`)** | Exports polygonal hair geometry (`V-Locks`, `Ribbons`, `Strands`, or `3D Tubes`) filtered by selected export groups and transformed by the shared UE5 Export Transform, optionally paired with the despilled reconstructed head mannequin (`MannequinHead` is always excluded in `Scalp Only` mode). |

---

## 🚀 Quick Start

### Prerequisites
- **Node.js** `>= 20` (or **Bun** `>= 1.1`)
- A **WebGPU**-capable browser (Chrome / Edge 113+, Safari 18+, Firefox Nightly; `Three.js WebGPURenderer` automatically falls back to its WebGL2 NodeMaterial backend if hardware WebGPU is unavailable).

### Installation & Development

```bash
# 1. Clone the repository
git clone https://github.com/vibegameengine/mesh-2-hair.git
cd mesh-2-hair

# 2. Install workspace dependencies
npm install

# 3. Start the development server at http://localhost:3000
npm run dev

# 4. Run TypeScript typechecking across the workspace
npm run lint

# 5. Build for production
npm run build
```

---

## 💻 Programmatic Hair Conversion API

You can run the complete 6-stage `mesh-2-hair` conversion and binary `.abc` Alembic export headlessly in TypeScript without mounting the studio UI:

```ts
import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import {
  convertMeshToHair,
  createDefaultGroomExportTransform,
  createGroomExportFilter,
  createStylizedHairMaterial,
  serializeStrandCloudToAlembicBytes,
} from '@vibegameengine/plugin-mesh2hair';

const gltf = await new GLTFLoader().loadAsync('/character_chromakey.glb');

// Run full 6-stage pipeline: Chroma-Key Despill -> 5 Zones -> Macro-Locks + Facial Hair -> Geometry
const result = convertMeshToHair(gltf.scene, {
  segmentation: { chromaSpillSuppression: 0.92 },
  trace: { strandCount: 16000 },
  geometry: { geometryType: 'vLocks' },
});

// Mount reconstructed head & anisotropic WebGPU hair groom into any Three.js scene:
const hairMaterial = createStylizedHairMaterial();
scene.add(new THREE.Mesh(result.mannequinGeometry, new THREE.MeshStandardMaterial()));
scene.add(new THREE.Mesh(result.hairGeometry, hairMaterial));

// Export binary Ogawa Alembic (.abc) filtered to Scalp Only with optional UE5 Z-Up calibration (cm)
// applied identically to render strands & simulation guides without altering generation:
const scalpOnly = createGroomExportFilter('scalpOnly');
const exportTransform = {
  ...createDefaultGroomExportTransform(), // { scale: 1, offsetXCm: 0, offsetYCm: 0, offsetZCm: 0 }
  scale: 1.0,
  offsetZCm: 0,
};
const abcBytes: Uint8Array = serializeStrandCloudToAlembicBytes(result.strands, {
  coordinateSpace: 'ue5MetaHumanCentimeters',
  volume: result.volume,
  sourceName: 'HeroCharacter',
  allowedGroups: scalpOnly,
  exportTransform,
});
```

---

## 🗂 Project & Sub-Package Structure

`vibegameengine/mesh-2-hair` is a focused hair-grooming project organized as a clean workspace where the 3D hair pipeline (`@vibegameengine/plugin-mesh2hair`) uses an isolated internal WebGPU viewport sub-package (`@vibegameengine/studio-engine`) as its 3D canvas dependency:

```text
mesh-2-hair/
├── packages/
│   ├── plugin-mesh2hair/              # @vibegameengine/plugin-mesh2hair — Core Hair Grooming Suite
│   │   └── src/
│   │       ├── mesh2hair/
│   │       │   ├── stages/
│   │       │   │   ├── 1_surfaceExtractor.ts    # 1.8m normalization, topology weld, UV chroma & olive-spill scan
│   │       │   │   ├── 2_flowFieldSolver.ts     # Curvature ridges, Sobel UV tensor, 7-pt spill-weighted color
│   │       │   │   ├── 3a_semanticClassifier.ts # 5-zone anatomy, oral barrier, linear unmixing & geodesic despill
│   │       │   │   ├── 3b_macroLockAnalyzer.ts  # Geodesic sculptural macro-lock spine decomposition
│   │       │   │   ├── 3_regionSegmenter.ts     # Scalp dome + coupled Dirichlet dermal skin reconstruction
│   │       │   │   ├── 4_strandTracer.ts        # Volumetric macro-locks + FUE shingled under-canopy
│   │       │   │   ├── 4c_facialHairModel.ts    # Biometric row-graded mustache, beard, stubble & eyebrows
│   │       │   │   ├── 5_geometryBuilder.ts     # Geometry builders: vLocks, ribbons, strands, 3D tubes
│   │       │   │   └── 6_hairShaderMaterial.ts  # WebGPU TSL NodeMaterial (Kajiya-Kay, Marschner TT, GPU skinning)
│   │       │   ├── groom/StrandSculptEngine.ts  # 120 Hz Blender-style Hair Curves sculpt brushes
│   │       │   ├── physics/ChaosHairSimulator.ts# 60 Hz FTL-XPBD Chaos/Niagara solver & anatomical capsules
│   │       │   └── export/                      # Native binary Ogawa Alembic (.abc), MetaHuman .py, .obj, .json
│   │       ├── ui/                              # 4-step Hair Inspector, Pipeline Splash, Sculpt Shelf, Overlays
│   │       └── i18n/                            # Typed UI localization catalog (English)
│   │
│   └── studio-engine/                 # @vibegameengine/studio-engine — Internal WebGPU 3D Viewport Sub-Package
│       └── src/                       # WebGPURenderer host, 50/50 ClippingGroup, Numpad camera, Undo/Redo, UI chrome
│
├── example/                           # Sample chroma-keyed .GLB character portraits for 1-click testing
├── src/                               # Application entry point & pipeline stage illustrations
└── LICENSE                            # MIT License
```

Sub-package documentation:
- [`packages/plugin-mesh2hair/README.md`](./packages/plugin-mesh2hair/README.md) — Core hair generation, sculpt, physics, and export architecture.
- [`packages/studio-engine/README.md`](./packages/studio-engine/README.md) — Internal WebGPU 3D viewport & workspace dependency (`@vibegameengine/studio-engine`).

---

## ⌨️ Blender-Style Shortcuts

| Shortcut / Input | Action |
| :--- | :--- |
| `LMB + Drag` *(or `MMB`)* | Orbit camera |
| `RMB + Drag` / `Shift + MMB` | Pan camera |
| `Mouse Wheel` | Dolly zoom |
| `1` / `3` / `7` | Front / Right / Top aligned views |
| `9` | Invert current axis view by `180°` (`Back` / `Left` / `Bottom`) |
| `5` | Toggle **Perspective (`Persp`) ↔ Orthographic (`Ortho`)** projection |
| `0` / `F` / `Home` | Frame studio portrait camera on character head |
| `G` / `R` / `S` | Transform gizmos: Move, Rotate, Scale |
| `Q` / `Esc` | Return to Orbit navigation / clear active root selection |
| `Tab` | Toggle **Growth Root & Flow Edit Mode (`Edit Roots`)** |
| `[` and `]` | Decrease / increase 3D sculpt or semantic zone brush radius |
| `Alt + LMB` *(in Sculpt)* | Invert active brush effect (e.g., shrink instead of grow) |
| `N` | Toggle **Render & Studio Lighting** drawer |
| `Ctrl + Z` | Undo (`Parameters`, `Zone Paint`, `3D Hair Sculpt`, `Root Edits`) |
| `Ctrl + Shift + Z` / `Ctrl + Y` | Redo |

---

## 📄 License

Released under the **[MIT License](./LICENSE)** © 2026 [VibeGameEngine](https://github.com/vibegameengine).
