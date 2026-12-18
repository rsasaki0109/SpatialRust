//! Single-image processing for the browser image playground.
//!
//! Every operation takes an explicitly copied RGBA8 frame, runs the CPU
//! `spatialrust-vision` implementation, and returns a new RGBA8 frame plus
//! optional keypoints. Nothing is uploaded or sent to a device.

use spatialrust_image::Image;
use spatialrust_vision::{
    adaptive_threshold, bilateral_filter, canny, clahe, detect_and_describe_orb, detect_fast,
    dilate, equalize_histogram, erode, gaussian_blur, laplacian, median_blur, morphology_ex,
    otsu_threshold_u8, sobel_l1_magnitude_u8, AdaptiveThresholdMethod, BorderMode, CannyOptions,
    FastOptions, Keypoint2, MorphologyOperation, MorphologyShape, OrbOptions, StructuringElement,
    ThresholdType, VisionError,
};

use crate::{WebError, WebResult};

/// Largest accepted side length in pixels; callers downscale photos first.
pub const IMAGE_PLAYGROUND_MAX_SIDE: usize = 2048;

/// One image operation with its parameters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ImageOperation {
    /// Luma (BT.601) grayscale.
    Grayscale,
    /// Separable Gaussian blur on RGB with the given sigma in pixels.
    GaussianBlur {
        /// Standard deviation in pixels (0.3..=20).
        sigma: f64,
    },
    /// Edge-preserving bilateral filter on RGB.
    Bilateral {
        /// Neighborhood diameter in pixels (3..=15).
        diameter: usize,
        /// Color sigma (1..=150).
        sigma_color: f64,
    },
    /// Per-channel median filter on RGB.
    Median {
        /// Odd aperture (3..=9).
        kernel: usize,
    },
    /// Global histogram equalization of luma.
    Equalize,
    /// Contrast-limited adaptive histogram equalization of luma.
    Clahe {
        /// Clip limit (0.5..=16).
        clip_limit: f64,
        /// Tiles per axis (2..=16).
        tiles: usize,
    },
    /// Canny edges on luma.
    Canny {
        /// Lower hysteresis threshold.
        low: f64,
        /// Upper hysteresis threshold.
        high: f64,
    },
    /// 3×3 Sobel L1 gradient magnitude, normalized for display.
    Sobel,
    /// Absolute 3×3 Laplacian, normalized for display.
    Laplacian,
    /// Otsu binarization of luma.
    Otsu,
    /// Gaussian adaptive binarization of luma.
    AdaptiveThreshold {
        /// Odd neighborhood size (3..=101).
        block: usize,
        /// Constant subtracted from the weighted mean.
        c: f64,
    },
    /// Morphology on luma with an elliptical element.
    Morphology {
        /// Which operation to run.
        kind: MorphologyKind,
        /// Odd element size in pixels (3..=31).
        size: usize,
    },
    /// ORB keypoints drawn over the original image.
    Orb {
        /// Maximum keypoints (10..=2000).
        max_features: usize,
        /// FAST threshold (5..=80).
        fast_threshold: u8,
    },
    /// FAST-9 corners with non-maximum suppression over the original image.
    Fast {
        /// FAST threshold (5..=80).
        threshold: u8,
    },
}

/// Morphology operations exposed by the playground.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MorphologyKind {
    /// Minimum filter.
    Erode,
    /// Maximum filter.
    Dilate,
    /// Erode then dilate.
    Open,
    /// Dilate then erode.
    Close,
    /// Dilate minus erode.
    Gradient,
}

impl ImageOperation {
    /// Parses an operation name and up to three numeric parameters from the UI.
    pub fn parse(name: &str, p: [f64; 3]) -> WebResult<Self> {
        let int = |value: f64| value.round().max(0.0) as usize;
        let odd = |value: f64| int(value) | 1;
        let byte = |value: f64| value.round().clamp(0.0, 255.0) as u8;
        Ok(match name {
            "grayscale" => Self::Grayscale,
            "gaussian" => Self::GaussianBlur { sigma: p[0] },
            "bilateral" => Self::Bilateral { diameter: odd(p[0]), sigma_color: p[1] },
            "median" => Self::Median { kernel: odd(p[0]) },
            "equalize" => Self::Equalize,
            "clahe" => Self::Clahe { clip_limit: p[0], tiles: int(p[1]) },
            "canny" => Self::Canny { low: p[0], high: p[1] },
            "sobel" => Self::Sobel,
            "laplacian" => Self::Laplacian,
            "otsu" => Self::Otsu,
            "adaptive" => Self::AdaptiveThreshold { block: odd(p[0]), c: p[1] },
            "erode" | "dilate" | "open" | "close" | "gradient" => Self::Morphology {
                kind: match name {
                    "erode" => MorphologyKind::Erode,
                    "dilate" => MorphologyKind::Dilate,
                    "open" => MorphologyKind::Open,
                    "close" => MorphologyKind::Close,
                    _ => MorphologyKind::Gradient,
                },
                size: odd(p[0]),
            },
            "orb" => Self::Orb { max_features: int(p[0]), fast_threshold: byte(p[1]) },
            "fast" => Self::Fast { threshold: byte(p[0]) },
            other => return Err(invalid(format!("unknown image operation `{other}`"))),
        })
    }

    fn validate(self) -> WebResult<Self> {
        let within = |ok: bool, what: &str| if ok { Ok(()) } else { Err(invalid(what.to_owned())) };
        match self {
            Self::GaussianBlur { sigma } => {
                within((0.3..=20.0).contains(&sigma), "Gaussian sigma must be within 0.3..=20")?
            }
            Self::Bilateral { diameter, sigma_color } => {
                within((3..=15).contains(&diameter), "bilateral diameter must be within 3..=15")?;
                within(
                    (1.0..=150.0).contains(&sigma_color),
                    "bilateral color sigma must be within 1..=150",
                )?
            }
            Self::Median { kernel } => {
                within((3..=9).contains(&kernel), "median aperture must be within 3..=9")?
            }
            Self::Clahe { clip_limit, tiles } => {
                within((0.5..=16.0).contains(&clip_limit), "CLAHE clip limit must be 0.5..=16")?;
                within((2..=16).contains(&tiles), "CLAHE tiles must be within 2..=16")?
            }
            Self::Canny { low, high } => within(
                (0.0..=1000.0).contains(&low) && (0.0..=1000.0).contains(&high) && low <= high,
                "Canny thresholds must satisfy 0 <= low <= high <= 1000",
            )?,
            Self::AdaptiveThreshold { block, c } => {
                within((3..=101).contains(&block), "adaptive block must be within 3..=101")?;
                within((-50.0..=50.0).contains(&c), "adaptive C must be within -50..=50")?
            }
            Self::Morphology { size, .. } => {
                within((3..=31).contains(&size), "morphology size must be within 3..=31")?
            }
            Self::Orb { max_features, fast_threshold } => {
                within((10..=2000).contains(&max_features), "ORB features must be 10..=2000")?;
                within((5..=80).contains(&fast_threshold), "FAST threshold must be 5..=80")?
            }
            Self::Fast { threshold } => {
                within((5..=80).contains(&threshold), "FAST threshold must be 5..=80")?
            }
            Self::Grayscale | Self::Equalize | Self::Sobel | Self::Laplacian | Self::Otsu => {}
        }
        Ok(self)
    }
}

/// Processed frame returned to the browser.
#[derive(Clone, Debug, PartialEq)]
pub struct ImagePlaygroundOutput {
    /// RGBA8 pixels with the input dimensions.
    pub rgba: Vec<u8>,
    /// Detected keypoints as `x, y, size, angle_degrees` (angle `NaN` if unoriented).
    pub keypoints: Vec<[f32; 4]>,
    /// Operation-specific scalar, e.g. the Otsu threshold; `NaN` if none.
    pub scalar: f64,
}

/// Runs `operation` on a packed RGBA8 frame.
pub fn process_rgba(
    rgba: &[u8],
    width: usize,
    height: usize,
    operation: ImageOperation,
) -> WebResult<ImagePlaygroundOutput> {
    if width == 0
        || height == 0
        || width > IMAGE_PLAYGROUND_MAX_SIDE
        || height > IMAGE_PLAYGROUND_MAX_SIDE
    {
        return Err(invalid(format!(
            "image sides must be within 1..={IMAGE_PLAYGROUND_MAX_SIDE}, got {width}x{height}"
        )));
    }
    if rgba.len() != width * height * 4 {
        return Err(invalid("RGBA buffer must hold width * height * 4 bytes".to_owned()));
    }
    let operation = operation.validate()?;
    let border3 = BorderMode::<u8, 3>::Reflect101;
    let border1 = BorderMode::<u8, 1>::Reflect101;
    let mut scalar = f64::NAN;
    let mut keypoints = Vec::new();

    let rgba_out = match operation {
        ImageOperation::GaussianBlur { sigma } => {
            let rgb = to_rgb(rgba, width, height)?;
            let kernel = ((sigma * 3.0).ceil() as usize * 2 + 1).max(3);
            from_rgb(
                gaussian_blur(rgb.view(), kernel, kernel, sigma, sigma, border3).map_err(vision)?,
            )
        }
        ImageOperation::Bilateral { diameter, sigma_color } => {
            let rgb = to_rgb(rgba, width, height)?;
            let sigma_space = diameter as f64 / 2.0;
            from_rgb(
                bilateral_filter(rgb.view(), diameter, sigma_color, sigma_space, border3)
                    .map_err(vision)?,
            )
        }
        ImageOperation::Median { kernel } => {
            let rgb = to_rgb(rgba, width, height)?;
            from_rgb(median_blur(rgb.view(), kernel, border3).map_err(vision)?)
        }
        ImageOperation::Grayscale => from_gray(&to_gray(rgba, width, height)?),
        ImageOperation::Equalize => {
            from_gray(&equalize_histogram(to_gray(rgba, width, height)?.view()).map_err(vision)?)
        }
        ImageOperation::Clahe { clip_limit, tiles } => from_gray(
            &clahe(to_gray(rgba, width, height)?.view(), clip_limit, tiles, tiles)
                .map_err(vision)?,
        ),
        ImageOperation::Canny { low, high } => {
            let options = CannyOptions {
                low_threshold: low,
                high_threshold: high,
                ..CannyOptions::default()
            };
            from_gray(&canny(to_gray(rgba, width, height)?.view(), options).map_err(vision)?)
        }
        ImageOperation::Sobel => {
            let magnitude = sobel_l1_magnitude_u8(to_gray(rgba, width, height)?.view(), border1)
                .map_err(vision)?;
            let values: Vec<f32> = magnitude.as_slice().iter().map(|&v| f32::from(v)).collect();
            from_luma_values(&normalize(&values))
        }
        ImageOperation::Laplacian => {
            let response = laplacian(to_gray(rgba, width, height)?.view(), 3, 1.0, 0.0, border1)
                .map_err(vision)?;
            let values: Vec<f32> = response.as_slice().iter().map(|v| v.abs()).collect();
            from_luma_values(&normalize(&values))
        }
        ImageOperation::Otsu => {
            let (selected, binary) =
                otsu_threshold_u8(to_gray(rgba, width, height)?.view(), 255, ThresholdType::Binary)
                    .map_err(vision)?;
            scalar = f64::from(selected);
            from_gray(&binary)
        }
        ImageOperation::AdaptiveThreshold { block, c } => from_gray(
            &adaptive_threshold(
                to_gray(rgba, width, height)?.view(),
                255,
                AdaptiveThresholdMethod::Gaussian,
                ThresholdType::Binary,
                block,
                c,
                border1,
            )
            .map_err(vision)?,
        ),
        ImageOperation::Morphology { kind, size } => {
            let gray = to_gray(rgba, width, height)?;
            let element = StructuringElement::try_new(MorphologyShape::Ellipse, size, size)
                .map_err(vision)?;
            let result = match kind {
                MorphologyKind::Erode => erode(gray.view(), &element, 1, border1),
                MorphologyKind::Dilate => dilate(gray.view(), &element, 1, border1),
                MorphologyKind::Open => {
                    morphology_ex(gray.view(), MorphologyOperation::Open, &element, 1, border1)
                }
                MorphologyKind::Close => {
                    morphology_ex(gray.view(), MorphologyOperation::Close, &element, 1, border1)
                }
                MorphologyKind::Gradient => {
                    morphology_ex(gray.view(), MorphologyOperation::Gradient, &element, 1, border1)
                }
            }
            .map_err(vision)?;
            from_gray(&result)
        }
        ImageOperation::Orb { max_features, fast_threshold } => {
            let options = OrbOptions { max_features, fast_threshold, ..OrbOptions::default() };
            let features = detect_and_describe_orb(to_gray(rgba, width, height)?.view(), options)
                .map_err(vision)?;
            keypoints = features.keypoints().iter().map(|&k| keypoint(k)).collect();
            scalar = keypoints.len() as f64;
            rgba.to_vec()
        }
        ImageOperation::Fast { threshold } => {
            let options = FastOptions { threshold, nonmax_suppression: true };
            let corners =
                detect_fast(to_gray(rgba, width, height)?.view(), options).map_err(vision)?;
            keypoints = corners.into_iter().map(keypoint).collect();
            scalar = keypoints.len() as f64;
            rgba.to_vec()
        }
    };
    Ok(ImagePlaygroundOutput { rgba: rgba_out, keypoints, scalar })
}

fn keypoint(k: Keypoint2) -> [f32; 4] {
    [k.x(), k.y(), k.size(), k.angle_degrees().unwrap_or(f32::NAN)]
}

fn to_rgb(rgba: &[u8], width: usize, height: usize) -> WebResult<Image<u8, 3>> {
    let data = rgba.chunks_exact(4).flat_map(|p| [p[0], p[1], p[2]]).collect();
    Image::try_new(width, height, data).map_err(image)
}

/// BT.601 luma with integer rounding: `(77 R + 150 G + 29 B + 128) >> 8`.
fn to_gray(rgba: &[u8], width: usize, height: usize) -> WebResult<Image<u8, 1>> {
    let data = rgba
        .chunks_exact(4)
        .map(|p| {
            let luma = 77 * u32::from(p[0]) + 150 * u32::from(p[1]) + 29 * u32::from(p[2]) + 128;
            (luma >> 8) as u8
        })
        .collect();
    Image::try_new(width, height, data).map_err(image)
}

fn from_rgb(rgb: Image<u8, 3>) -> Vec<u8> {
    rgb.as_slice().chunks_exact(3).flat_map(|p| [p[0], p[1], p[2], 255]).collect()
}

fn from_gray(gray: &Image<u8, 1>) -> Vec<u8> {
    gray.as_slice().iter().flat_map(|&v| [v, v, v, 255]).collect()
}

fn from_luma_values(values: &[u8]) -> Vec<u8> {
    values.iter().flat_map(|&v| [v, v, v, 255]).collect()
}

/// Maps non-negative responses to 0..=255 using the 99.5th percentile as white,
/// so a few extreme pixels do not darken the whole result.
fn normalize(values: &[f32]) -> Vec<u8> {
    let mut sorted: Vec<f32> = values.iter().copied().filter(|v| v.is_finite()).collect();
    if sorted.is_empty() {
        return vec![0; values.len()];
    }
    let index = ((sorted.len() - 1) as f64 * 0.995) as usize;
    let (_, &mut white, _) = sorted.select_nth_unstable_by(index, f32::total_cmp);
    let scale = if white > 0.0 { 255.0 / white } else { 0.0 };
    values.iter().map(|&v| (v * scale).clamp(0.0, 255.0) as u8).collect()
}

fn invalid(message: String) -> WebError {
    WebError::ImagePlayground(message)
}

fn vision(error: VisionError) -> WebError {
    invalid(error.to_string())
}

fn image(error: spatialrust_image::ImageError) -> WebError {
    invalid(error.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 64×48 frame: dark left half, bright right half, and a bright square.
    fn test_frame() -> (Vec<u8>, usize, usize) {
        let (width, height) = (64, 48);
        let mut rgba = Vec::with_capacity(width * height * 4);
        for y in 0..height {
            for x in 0..width {
                let inside_square = (8..24).contains(&x) && (12..28).contains(&y);
                let value = if inside_square || x >= 32 { 220 } else { 30 };
                rgba.extend_from_slice(&[value, value / 2, 255 - value, 255]);
            }
        }
        (rgba, width, height)
    }

    fn luma_at(rgba: &[u8], width: usize, x: usize, y: usize) -> u8 {
        rgba[(y * width + x) * 4]
    }

    #[test]
    fn every_operation_preserves_dimensions_and_alpha() {
        let (rgba, width, height) = test_frame();
        let names = [
            ("grayscale", [0.0; 3]),
            ("gaussian", [2.0, 0.0, 0.0]),
            ("bilateral", [7.0, 40.0, 0.0]),
            ("median", [5.0, 0.0, 0.0]),
            ("equalize", [0.0; 3]),
            ("clahe", [2.0, 4.0, 0.0]),
            ("canny", [50.0, 150.0, 0.0]),
            ("sobel", [0.0; 3]),
            ("laplacian", [0.0; 3]),
            ("otsu", [0.0; 3]),
            ("adaptive", [11.0, 2.0, 0.0]),
            ("erode", [5.0, 0.0, 0.0]),
            ("dilate", [5.0, 0.0, 0.0]),
            ("open", [5.0, 0.0, 0.0]),
            ("close", [5.0, 0.0, 0.0]),
            ("gradient", [5.0, 0.0, 0.0]),
            ("orb", [200.0, 20.0, 0.0]),
            ("fast", [20.0, 0.0, 0.0]),
        ];
        for (name, params) in names {
            let operation = ImageOperation::parse(name, params).unwrap();
            let output = process_rgba(&rgba, width, height, operation)
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            assert_eq!(output.rgba.len(), rgba.len(), "{name}");
            assert!(output.rgba.chunks_exact(4).all(|p| p[3] == 255), "{name}");
        }
    }

    #[test]
    fn edges_and_binarization_follow_the_step() {
        let (rgba, width, height) = test_frame();
        let canny =
            process_rgba(&rgba, width, height, ImageOperation::Canny { low: 50.0, high: 150.0 })
                .unwrap();
        // Strong edge on the x = 31/32 step, none in flat regions.
        assert!((30..=33).any(|x| luma_at(&canny.rgba, width, x, 40) == 255));
        assert_eq!(luma_at(&canny.rgba, width, 45, 40), 0);
        assert_eq!(luma_at(&canny.rgba, width, 2, 40), 0);

        let otsu = process_rgba(&rgba, width, height, ImageOperation::Otsu).unwrap();
        assert!(otsu.scalar > 30.0 && otsu.scalar < 220.0, "threshold {}", otsu.scalar);
        assert_eq!(luma_at(&otsu.rgba, width, 2, 2), 0);
        assert_eq!(luma_at(&otsu.rgba, width, 50, 2), 255);
    }

    #[test]
    fn fast_finds_an_isolated_bright_dot() {
        let (mut rgba, width, height) = test_frame();
        // A single bright pixel in the dark region is a strict FAST maximum.
        let dot = (38 * width + 20) * 4;
        rgba[dot..dot + 3].copy_from_slice(&[255, 255, 255]);
        let fast =
            process_rgba(&rgba, width, height, ImageOperation::Fast { threshold: 20 }).unwrap();
        assert_eq!(fast.scalar as usize, fast.keypoints.len());
        assert!(
            fast.keypoints.iter().any(|k| k[0] == 20.0 && k[1] == 38.0),
            "{:?}",
            fast.keypoints
        );
        assert_eq!(fast.rgba, rgba, "overlay operations return the original pixels");
    }

    #[test]
    fn rejects_bad_input_and_parameters() {
        let (rgba, width, height) = test_frame();
        assert!(process_rgba(&rgba[..10], width, height, ImageOperation::Grayscale).is_err());
        assert!(process_rgba(&rgba, 0, height, ImageOperation::Grayscale).is_err());
        assert!(process_rgba(&[0; 4 * 4096], 4096, 1, ImageOperation::Grayscale).is_err());
        assert!(ImageOperation::parse("sharpen", [0.0; 3]).is_err());
        assert!(process_rgba(&rgba, width, height, ImageOperation::GaussianBlur { sigma: 0.0 })
            .is_err());
        assert!(process_rgba(
            &rgba,
            width,
            height,
            ImageOperation::Canny { low: 200.0, high: 100.0 }
        )
        .is_err());
        assert_eq!(
            ImageOperation::parse("median", [4.0, 0.0, 0.0]).unwrap(),
            ImageOperation::Median { kernel: 5 },
            "even apertures are rounded up to odd"
        );
    }
}
