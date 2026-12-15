# Modifications

This is a modified version of [Brush](https://github.com/ArthurBrussee/brush) (Apache-2.0),
used by ViewerStudio for "Create Gaussian Splat" in the browser.

Changed files carry a "Modified by ViewerStudio" line at the top. The changes include camera
pose refinement during training, the embedding API for ViewerStudio (apps/brush-app/src/wasm.rs),
camera controls that follow ViewerStudio's presets, and fixes for the web build. The full list
of changes is the git history of this repository compared with the upstream project.

cubecl is used from a modified fork: https://github.com/thomaspurviance123-a11y/cubecl
(branch viewerstudio/fixes, MIT OR Apache-2.0).
