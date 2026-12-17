//! Staged point-cloud pipeline for the browser playground.
//!
//! The playground runs the same CPU stages as the README hero
//! (voxel centroids → RANSAC plane → Euclidean clusters) on a deterministic
//! procedural tabletop scene or on user-supplied XYZ positions. Each stage
//! caches its output so a UI can rerun only the stages downstream of a
//! changed parameter. All buffers stay on the CPU; nothing is copied to a
//! device implicitly.

use spatialrust_core::{HasPositions3, PointBuffer, PointCloud, PointCloudBuilder};
use spatialrust_filtering::{PointCloudFilter, VoxelGridDownsample, VoxelGridDownsampleConfig};
use spatialrust_segmentation::{
    EuclideanClusterConfig, EuclideanClusterExtractor, RansacPlaneConfig, RansacPlaneSegmenter,
};

use crate::{WebError, WebResult};

/// Label assigned to dominant-plane inliers in [`PointCloudPlayground::labels`].
pub const PLAYGROUND_PLANE_LABEL: i32 = -2;
/// Label assigned to points outside any accepted cluster.
pub const PLAYGROUND_NOISE_LABEL: i32 = -1;
/// Upper bound on input points accepted by the playground.
pub const PLAYGROUND_MAX_POINTS: usize = 400_000;

/// Parameters of the procedural tabletop scene.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlaygroundSceneConfig {
    /// Deterministic random seed.
    pub seed: u32,
    /// Number of objects placed on the table (0..=12).
    pub objects: u32,
    /// Gaussian-like sensor noise standard deviation in meters.
    pub noise: f32,
    /// Approximate number of surface samples per square meter.
    pub density: f32,
}

impl Default for PlaygroundSceneConfig {
    fn default() -> Self {
        Self { seed: 7, objects: 6, noise: 0.003, density: 24_000.0 }
    }
}

/// Small deterministic xorshift generator; keeps the scene reproducible across targets.
struct SceneRng(u64);

impl SceneRng {
    fn new(seed: u32) -> Self {
        Self(u64::from(seed).wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    /// Uniform sample in `[0, 1)`.
    fn unit(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1_u64 << 24) as f32
    }

    fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.unit()
    }

    /// Approximate normal sample (Irwin–Hall with four uniforms).
    fn gaussian(&mut self) -> f32 {
        (self.unit() + self.unit() + self.unit() + self.unit() - 2.0) * 1.732_050_8
    }
}

/// Generates a deterministic tabletop scene as interleaved `x, y, z` positions (z up).
///
/// The table is a 1.6 m × 1.0 m plane at `z = 0` with a few objects
/// (boxes, spheres, cylinders) resting on it and sparse floating clutter.
pub fn generate_tabletop_scene(config: PlaygroundSceneConfig) -> WebResult<Vec<f32>> {
    if !(config.noise.is_finite() && (0.0..=0.05).contains(&config.noise)) {
        return Err(WebError::Playground("scene noise must be within 0..=0.05 m".to_owned()));
    }
    if !(config.density.is_finite() && (1_000.0..=80_000.0).contains(&config.density)) {
        return Err(WebError::Playground(
            "scene density must be within 1000..=80000 samples/m²".to_owned(),
        ));
    }
    if config.objects > 12 {
        return Err(WebError::Playground("scene supports at most 12 objects".to_owned()));
    }

    let mut rng = SceneRng::new(config.seed);
    let mut out = Vec::new();
    let density = config.density;
    let noise = config.noise;
    let mut push = |rng: &mut SceneRng, x: f32, y: f32, z: f32| {
        out.push(x + noise * rng.gaussian());
        out.push(y + noise * rng.gaussian());
        out.push(z + noise * rng.gaussian());
    };

    // Table top.
    let (half_w, half_d) = (0.8_f32, 0.5_f32);
    let table_samples = (density * 4.0 * half_w * half_d) as usize;
    for _ in 0..table_samples {
        let x = rng.range(-half_w, half_w);
        let y = rng.range(-half_d, half_d);
        push(&mut rng, x, y, 0.0);
    }

    // Objects on a jittered grid so they rarely overlap.
    let cols = 4_u32;
    for index in 0..config.objects {
        let (col, row) = (index % cols, index / cols);
        let cx = -0.6 + 0.4 * col as f32 + rng.range(-0.06, 0.06);
        let cy = -0.3 + 0.3 * row as f32 + rng.range(-0.04, 0.04);
        match rng.next_u64() % 3 {
            0 => {
                // Axis-aligned box: sample the four sides and the top.
                let (sx, sy, sz) =
                    (rng.range(0.06, 0.14), rng.range(0.06, 0.12), rng.range(0.05, 0.22));
                let faces = [
                    (sx * sy, 0_u8), // top
                    (sx * sz, 1),
                    (sx * sz, 2),
                    (sy * sz, 3),
                    (sy * sz, 4),
                ];
                for (area, face) in faces {
                    for _ in 0..(density * 4.0 * area) as usize {
                        let (u, v) = (rng.range(-1.0, 1.0), rng.range(0.0, 1.0));
                        let (x, y, z) = match face {
                            0 => (cx + sx * u, cy + sy * rng.range(-1.0, 1.0), 2.0 * sz),
                            1 => (cx + sx * u, cy - sy, 2.0 * sz * v),
                            2 => (cx + sx * u, cy + sy, 2.0 * sz * v),
                            3 => (cx - sx, cy + sy * u, 2.0 * sz * v),
                            _ => (cx + sx, cy + sy * u, 2.0 * sz * v),
                        };
                        push(&mut rng, x, y, z);
                    }
                }
            }
            1 => {
                // Sphere resting on the table.
                let r = rng.range(0.05, 0.11);
                let samples = (density * 4.0 * core::f32::consts::PI * r * r) as usize;
                for _ in 0..samples {
                    let z = rng.range(-1.0, 1.0);
                    let theta = rng.range(0.0, core::f32::consts::TAU);
                    let s = (1.0 - z * z).sqrt();
                    push(&mut rng, cx + r * s * theta.cos(), cy + r * s * theta.sin(), r + r * z);
                }
            }
            _ => {
                // Upright cylinder with a top cap.
                let r = rng.range(0.035, 0.07);
                let h = rng.range(0.1, 0.3);
                let side = (density * core::f32::consts::TAU * r * h) as usize;
                for _ in 0..side {
                    let theta = rng.range(0.0, core::f32::consts::TAU);
                    let z = rng.range(0.0, h);
                    push(&mut rng, cx + r * theta.cos(), cy + r * theta.sin(), z);
                }
                let cap = (density * core::f32::consts::PI * r * r) as usize;
                for _ in 0..cap {
                    let rr = r * rng.unit().sqrt();
                    let theta = rng.range(0.0, core::f32::consts::TAU);
                    push(&mut rng, cx + rr * theta.cos(), cy + rr * theta.sin(), h);
                }
            }
        }
    }

    // Sparse floating clutter that clustering should reject as noise.
    for _ in 0..(table_samples / 400) {
        let x = rng.range(-half_w, half_w);
        let y = rng.range(-half_d, half_d);
        let z = rng.range(0.05, 0.6);
        push(&mut rng, x, y, z);
    }

    Ok(out)
}

fn cloud_from_xyz(positions: &[f32]) -> WebResult<PointCloud> {
    if positions.len() % 3 != 0 {
        return Err(WebError::Playground("positions must be interleaved x, y, z".to_owned()));
    }
    let count = positions.len() / 3;
    if count == 0 {
        return Err(WebError::Playground("input cloud is empty".to_owned()));
    }
    if count > PLAYGROUND_MAX_POINTS {
        return Err(WebError::Playground(format!(
            "playground accepts at most {PLAYGROUND_MAX_POINTS} points, got {count}"
        )));
    }
    let mut builder = PointCloudBuilder::xyz();
    for chunk in positions.chunks_exact(3) {
        if !chunk.iter().all(|value| value.is_finite()) {
            return Err(WebError::Playground("positions must be finite".to_owned()));
        }
        builder.push_point(chunk.iter().copied()).map_err(core_error)?;
    }
    builder.build().map_err(core_error)
}

fn core_error(error: spatialrust_core::SpatialError) -> WebError {
    WebError::Playground(error.to_string())
}

fn append_xyz(cloud: &PointCloud, out: &mut Vec<f32>) -> WebResult<()> {
    let (x, y, z) = cloud.positions3().map_err(core_error)?;
    out.reserve(x.len() * 3);
    for ((&x, &y), &z) in x.iter().zip(y).zip(z) {
        out.extend_from_slice(&[x, y, z]);
    }
    Ok(())
}

/// Result summary of the plane stage.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlaygroundPlane {
    /// Unit normal `(nx, ny, nz)` and offset `d` of `n · p + d = 0`.
    pub coefficients: [f32; 4],
    /// Number of inliers.
    pub inliers: usize,
}

/// Cached, staged CPU pipeline: input → voxel → plane → clusters.
#[derive(Clone, Debug, Default)]
pub struct PointCloudPlayground {
    input: Option<PointCloud>,
    voxel: Option<PointCloud>,
    plane: Option<(PlaygroundPlane, PointCloud, PointCloud)>,
    labels: Vec<i32>,
    positions: Vec<f32>,
    cluster_sizes: Vec<usize>,
}

impl PointCloudPlayground {
    /// Creates an empty playground.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Replaces the input with interleaved XYZ positions and clears all stages.
    pub fn set_input(&mut self, positions: &[f32]) -> WebResult<usize> {
        let cloud = cloud_from_xyz(positions)?;
        let len = cloud.len();
        *self = Self { input: Some(cloud), ..Self::default() };
        Ok(len)
    }

    /// Number of input points.
    #[must_use]
    pub fn input_len(&self) -> usize {
        self.input.as_ref().map_or(0, PointCloud::len)
    }

    /// Interleaved XYZ positions of the input cloud.
    pub fn input_positions(&self) -> WebResult<Vec<f32>> {
        let mut out = Vec::new();
        if let Some(cloud) = &self.input {
            append_xyz(cloud, &mut out)?;
        }
        Ok(out)
    }

    /// Runs voxel-centroid downsampling; invalidates later stages.
    pub fn run_voxel(&mut self, leaf_size: f32) -> WebResult<usize> {
        if !(leaf_size.is_finite() && (0.002..=0.5).contains(&leaf_size)) {
            return Err(WebError::Playground("leaf size must be within 0.002..=0.5 m".to_owned()));
        }
        let input = self.input.as_ref().ok_or_else(|| missing("input"))?;
        let cloud = VoxelGridDownsample::new(VoxelGridDownsampleConfig::centroid(leaf_size))
            .filter(input)
            .map_err(core_error)?;
        let len = cloud.len();
        self.voxel = Some(cloud);
        self.plane = None;
        self.clear_clusters();
        Ok(len)
    }

    /// Interleaved XYZ positions after voxel downsampling.
    pub fn voxel_positions(&self) -> WebResult<Vec<f32>> {
        let mut out = Vec::new();
        if let Some(cloud) = &self.voxel {
            append_xyz(cloud, &mut out)?;
        }
        Ok(out)
    }

    /// Segments the dominant plane of the voxel output; invalidates clusters.
    pub fn run_plane(
        &mut self,
        distance_threshold: f32,
        max_iterations: usize,
        seed: u64,
    ) -> WebResult<PlaygroundPlane> {
        if !(distance_threshold.is_finite() && (0.001..=0.2).contains(&distance_threshold)) {
            return Err(WebError::Playground(
                "plane distance threshold must be within 0.001..=0.2 m".to_owned(),
            ));
        }
        if !(1..=10_000).contains(&max_iterations) {
            return Err(WebError::Playground("RANSAC iterations must be 1..=10000".to_owned()));
        }
        let voxel = self.voxel.as_ref().ok_or_else(|| missing("voxel"))?;
        let result = RansacPlaneSegmenter::new(RansacPlaneConfig {
            distance_threshold,
            max_iterations,
            min_inliers: 3,
            seed,
            ..RansacPlaneConfig::default()
        })
        .segment(voxel)
        .map_err(core_error)?;
        let n = result.model.normal;
        let plane = PlaygroundPlane {
            coefficients: [n.x, n.y, n.z, result.model.d],
            inliers: result.inlier_count,
        };
        self.plane = Some((plane, result.inliers, result.outliers));
        self.clear_clusters();
        Ok(plane)
    }

    /// Clusters the plane outliers; returns the number of accepted clusters.
    pub fn run_clusters(&mut self, tolerance: f32, min_cluster_size: usize) -> WebResult<usize> {
        if !(tolerance.is_finite() && (0.002..=0.5).contains(&tolerance)) {
            return Err(WebError::Playground(
                "cluster tolerance must be within 0.002..=0.5 m".to_owned(),
            ));
        }
        let (_, inliers, outliers) = self.plane.as_ref().ok_or_else(|| missing("plane"))?;
        let result = EuclideanClusterExtractor::new(EuclideanClusterConfig::with_tolerance(
            tolerance,
            min_cluster_size.max(1),
        ))
        .extract(outliers)
        .map_err(core_error)?;
        let cluster_labels = if result.cloud.is_empty() {
            Vec::new()
        } else {
            match result.cloud.field("label").map_err(core_error)? {
                PointBuffer::I32(values) => values.clone(),
                _ => return Err(WebError::Playground("cluster labels must be i32".to_owned())),
            }
        };

        let mut positions = Vec::new();
        append_xyz(inliers, &mut positions)?;
        append_xyz(&result.cloud, &mut positions)?;
        let mut labels = vec![PLAYGROUND_PLANE_LABEL; inliers.len()];
        labels.extend(cluster_labels);
        self.positions = positions;
        self.labels = labels;
        self.cluster_sizes = result.cluster_sizes;
        Ok(result.cluster_count)
    }

    /// Interleaved XYZ positions matching [`Self::labels`]: plane inliers, then outliers.
    #[must_use]
    pub fn labeled_positions(&self) -> &[f32] {
        &self.positions
    }

    /// Per-point labels: [`PLAYGROUND_PLANE_LABEL`], [`PLAYGROUND_NOISE_LABEL`], or a cluster id.
    #[must_use]
    pub fn labels(&self) -> &[i32] {
        &self.labels
    }

    /// Point count of each accepted cluster, in label order.
    #[must_use]
    pub fn cluster_sizes(&self) -> &[usize] {
        &self.cluster_sizes
    }

    fn clear_clusters(&mut self) {
        self.labels.clear();
        self.positions.clear();
        self.cluster_sizes.clear();
    }
}

fn missing(stage: &str) -> WebError {
    WebError::Playground(format!("run the {stage} stage first"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scene_is_deterministic_and_seed_sensitive() {
        let config = PlaygroundSceneConfig::default();
        let a = generate_tabletop_scene(config).unwrap();
        let b = generate_tabletop_scene(config).unwrap();
        let c = generate_tabletop_scene(PlaygroundSceneConfig { seed: 8, ..config }).unwrap();
        assert_eq!(a, b);
        assert_ne!(a, c);
        assert_eq!(a.len() % 3, 0);
        assert!(a.len() / 3 > 20_000);
    }

    #[test]
    fn scene_rejects_out_of_range_parameters() {
        let config = PlaygroundSceneConfig::default();
        assert!(generate_tabletop_scene(PlaygroundSceneConfig { noise: 1.0, ..config }).is_err());
        assert!(generate_tabletop_scene(PlaygroundSceneConfig { objects: 13, ..config }).is_err());
        assert!(
            generate_tabletop_scene(PlaygroundSceneConfig { density: f32::NAN, ..config }).is_err()
        );
    }

    #[test]
    fn pipeline_finds_table_plane_and_objects() {
        let scene = generate_tabletop_scene(PlaygroundSceneConfig {
            seed: 3,
            objects: 4,
            noise: 0.002,
            ..PlaygroundSceneConfig::default()
        })
        .unwrap();
        let mut playground = PointCloudPlayground::new();
        let raw = playground.set_input(&scene).unwrap();
        let voxels = playground.run_voxel(0.02).unwrap();
        assert!(voxels > 0 && voxels < raw);

        let plane = playground.run_plane(0.01, 500, 42).unwrap();
        let [nx, ny, nz, d] = plane.coefficients;
        assert!(nz.abs() > 0.99, "table normal should be vertical: {nx} {ny} {nz}");
        assert!(d.abs() < 0.01, "table should sit at z = 0, got d = {d}");
        assert!(plane.inliers * 2 > voxels, "table should dominate the scene");

        let clusters = playground.run_clusters(0.04, 15).unwrap();
        assert_eq!(clusters, 4, "sizes: {:?}", playground.cluster_sizes());
        assert_eq!(playground.labels().len() * 3, playground.labeled_positions().len());
        assert_eq!(playground.labels().len(), voxels);
        assert!(playground.labels().contains(&PLAYGROUND_NOISE_LABEL));
    }

    #[test]
    fn stages_require_their_inputs_and_invalidate_downstream() {
        let mut playground = PointCloudPlayground::new();
        assert!(playground.run_voxel(0.02).is_err());
        playground
            .set_input(&[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0])
            .unwrap();
        assert!(playground.run_plane(0.01, 10, 1).is_err());
        playground.run_voxel(0.1).unwrap();
        playground.run_plane(0.01, 10, 1).unwrap();
        playground.run_clusters(0.5, 1).unwrap();
        assert!(!playground.labels().is_empty());
        playground.run_voxel(0.1).unwrap();
        assert!(playground.labels().is_empty());
        assert!(playground.run_clusters(0.5, 1).is_err());
    }

    #[test]
    fn input_validation() {
        let mut playground = PointCloudPlayground::new();
        assert!(playground.set_input(&[0.0, 1.0]).is_err());
        assert!(playground.set_input(&[0.0, f32::NAN, 1.0]).is_err());
        assert!(playground.set_input(&[]).is_err());
        playground.set_input(&[0.0, 0.0, 0.0]).unwrap();
        assert!(playground.run_voxel(0.0).is_err());
    }
}
