//! Portable Web viewer state, bounded remote ranges, and an optional WebGPU bridge.

#![deny(unsafe_code)]
#![warn(missing_docs)]

#[cfg(feature = "camera-tracking")]
mod camera_tracking;
mod error;
#[cfg(feature = "webgpu")]
mod gpu;
#[cfg(feature = "image-playground")]
mod image_playground;
#[cfg(feature = "pointcloud-playground")]
mod pointcloud_playground;
mod range;
mod state;
#[cfg(feature = "wasm")]
mod wasm;

#[cfg(feature = "camera-tracking")]
pub use camera_tracking::{CameraTrack, CameraTrackReport, CameraTracker, CameraTrackingStatus};
pub use error::{WebError, WebResult};
#[cfg(feature = "webgpu")]
pub use gpu::{WebGpuFrame, WebGpuViewer};
#[cfg(feature = "image-playground")]
pub use image_playground::{
    process_rgba, ImageOperation, ImagePlayground, ImagePlaygroundOutput, MorphologyKind,
    IMAGE_PLAYGROUND_MAX_SIDE,
};
#[cfg(feature = "pointcloud-playground")]
pub use pointcloud_playground::{
    generate_tabletop_scene, PlaygroundPlane, PlaygroundSceneConfig, PointCloudPlayground,
    PLAYGROUND_MAX_POINTS, PLAYGROUND_NOISE_LABEL, PLAYGROUND_PLANE_LABEL,
};
pub use range::{
    ByteRange, RangeAdmissionReceipt, RangeBudget, RangeCache, RangePlan, RangePlanner,
};
pub use state::{BrowserInput, WebViewerState, WEB_VIEWER_STATE_VERSION};
#[cfg(all(feature = "wasm", feature = "camera-tracking"))]
pub use wasm::BrowserCameraTracker;
#[cfg(all(feature = "wasm", feature = "image-playground"))]
pub use wasm::BrowserImagePlayground;
#[cfg(all(feature = "wasm", feature = "pointcloud-playground"))]
pub use wasm::BrowserPointCloudPlayground;
#[cfg(feature = "wasm")]
pub use wasm::{bounded_fetch_range, BrowserRangeAbort, BrowserViewer};
