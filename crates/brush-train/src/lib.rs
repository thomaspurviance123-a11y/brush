// Modified by ViewerStudio (2026). Changes: see the git history at https://github.com/thomaspurviance123-a11y/brush
#![recursion_limit = "256"]

pub mod bilagrid;
pub mod config;
pub mod eval;
pub mod lod;
pub mod msg;
pub mod pose;
pub mod roi;
pub mod train;

mod adam_scaled;
mod multinomial;
mod quat_vec;
mod stats;

mod splat_init;

pub use splat_init::{RandomSplatsConfig, create_random_splats, to_init_splats};
