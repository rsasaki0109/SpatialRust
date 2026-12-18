//! Frame processing for the browser image playground (EasyImageProcessing).
//!
//! Every operation takes an explicitly copied RGBA8 frame, runs the CPU
//! `spatialrust-vision` implementation, and returns a new RGBA8 frame plus
//! optional keypoints. Nothing is uploaded or sent to a device.
//!
//! [`ImagePlayground`] keeps the previous frame's luma so that temporal
//! operations (motion detection, optical flow) work on a live camera feed;
//! [`process_rgba`] is the stateless single-image entry point.

use spatialrust_image::Image;
use spatialrust_vision::{
    adaptive_threshold, bilateral_filter, box_blur, canny, clahe, connected_components_u8,
    dense_flow_block_match, detect_and_describe_orb, detect_fast, detect_harris, detect_shi_tomasi,
    dilate, distance_transform_edt, equalize_histogram, erode, filter2d, find_contours,
    gaussian_blur, gray_world_white_balance, laplacian, median_blur, morphology_ex,
    otsu_threshold_u8, pyr_down, rgb_to_hsv, scharr, sobel_l1_magnitude_u8,
    AdaptiveThresholdMethod, BinaryMask, BorderMode, CannyOptions, Connectivity,
    CornerSelectionOptions, DenseFlowOptions, FastOptions, HarrisOptions, Kernel2D, Keypoint2,
    MorphologyOperation, MorphologyShape, OrbOptions, ShiTomasiOptions, StructuringElement,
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
    /// Color negative.
    Invert,
    /// Hue of every pixel at full saturation; unsaturated pixels stay gray.
    Hue,
    /// Gray-world white balance on RGB.
    WhiteBalance,
    /// Box (mean) blur on RGB.
    BoxBlur {
        /// Odd kernel size (3..=31).
        size: usize,
    },
    /// 3×3 Laplacian sharpening on RGB.
    Sharpen {
        /// Sharpening strength (0.1..=5).
        amount: f64,
    },
    /// Relief effect on luma (directional derivative around mid-gray).
    Emboss,
    /// Block-mean mosaic on RGB.
    Pixelate {
        /// Block side in pixels (2..=64).
        block: usize,
    },
    /// Cartoon look: smoothed, posterized color with dark adaptive-threshold outlines.
    Cartoon {
        /// Color levels per channel (2..=16).
        levels: usize,
        /// Outline sensitivity, the adaptive-threshold constant (1..=30).
        edge: f64,
    },
    /// 3×3 Scharr gradient magnitude, normalized for display.
    Scharr,
    /// Harris corners over the original image.
    Harris {
        /// Maximum corners (10..=1000).
        max_corners: usize,
    },
    /// Shi–Tomasi corners over the original image.
    ShiTomasi {
        /// Maximum corners (10..=1000).
        max_corners: usize,
    },
    /// Euclidean distance transform of the Otsu foreground, false-colored.
    DistanceTransform,
    /// 8-connected components of the Otsu foreground, one color per label.
    Components,
    /// Otsu foreground contours drawn over the original image.
    Contours,
    /// Frame-difference motion mask over the dimmed original (needs a previous frame).
    Motion {
        /// Per-pixel luma difference counted as motion (5..=100).
        threshold: u8,
    },
    /// Block-matching dense optical flow, color-coded by direction (needs a previous frame).
    OpticalFlow {
        /// Search radius in quarter-resolution pixels (2..=8).
        search: usize,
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
    /// Input minus opening: small bright details.
    TopHat,
    /// Closing minus input: small dark details.
    BlackHat,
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
            "erode" | "dilate" | "open" | "close" | "gradient" | "tophat" | "blackhat" => {
                Self::Morphology {
                    kind: match name {
                        "erode" => MorphologyKind::Erode,
                        "dilate" => MorphologyKind::Dilate,
                        "open" => MorphologyKind::Open,
                        "close" => MorphologyKind::Close,
                        "gradient" => MorphologyKind::Gradient,
                        "tophat" => MorphologyKind::TopHat,
                        _ => MorphologyKind::BlackHat,
                    },
                    size: odd(p[0]),
                }
            }
            "orb" => Self::Orb { max_features: int(p[0]), fast_threshold: byte(p[1]) },
            "fast" => Self::Fast { threshold: byte(p[0]) },
            "invert" => Self::Invert,
            "hue" => Self::Hue,
            "whitebalance" => Self::WhiteBalance,
            "box" => Self::BoxBlur { size: odd(p[0]) },
            "sharpen" => Self::Sharpen { amount: p[0] },
            "emboss" => Self::Emboss,
            "pixelate" => Self::Pixelate { block: int(p[0]) },
            "cartoon" => Self::Cartoon { levels: int(p[0]), edge: p[1] },
            "scharr" => Self::Scharr,
            "harris" => Self::Harris { max_corners: int(p[0]) },
            "shitomasi" => Self::ShiTomasi { max_corners: int(p[0]) },
            "distance" => Self::DistanceTransform,
            "components" => Self::Components,
            "contours" => Self::Contours,
            "motion" => Self::Motion { threshold: byte(p[0]) },
            "flow" => Self::OpticalFlow { search: int(p[0]) },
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
            Self::BoxBlur { size } => {
                within((3..=31).contains(&size), "box size must be within 3..=31")?
            }
            Self::Sharpen { amount } => {
                within((0.1..=5.0).contains(&amount), "sharpen amount must be within 0.1..=5")?
            }
            Self::Pixelate { block } => {
                within((2..=64).contains(&block), "pixel block must be within 2..=64")?
            }
            Self::Cartoon { levels, edge } => {
                within((2..=16).contains(&levels), "cartoon levels must be within 2..=16")?;
                within((1.0..=30.0).contains(&edge), "cartoon edge must be within 1..=30")?
            }
            Self::Harris { max_corners } | Self::ShiTomasi { max_corners } => {
                within((10..=1000).contains(&max_corners), "corners must be within 10..=1000")?
            }
            Self::Motion { threshold } => {
                within((5..=100).contains(&threshold), "motion threshold must be within 5..=100")?
            }
            Self::OpticalFlow { search } => {
                within((2..=8).contains(&search), "flow search radius must be within 2..=8")?
            }
            Self::Grayscale
            | Self::Equalize
            | Self::Sobel
            | Self::Laplacian
            | Self::Otsu
            | Self::Invert
            | Self::Hue
            | Self::WhiteBalance
            | Self::Emboss
            | Self::Scharr
            | Self::DistanceTransform
            | Self::Components
            | Self::Contours => {}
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

/// Runs `operation` on a single packed RGBA8 frame (no previous frame, so
/// motion and optical flow report no movement).
pub fn process_rgba(
    rgba: &[u8],
    width: usize,
    height: usize,
    operation: ImageOperation,
) -> WebResult<ImagePlaygroundOutput> {
    ImagePlayground::default().process(rgba, width, height, operation)
}

/// Frame processor that remembers the previous frame's luma for temporal operations.
#[derive(Clone, Debug, Default)]
pub struct ImagePlayground {
    previous: Option<Image<u8, 1>>,
}

impl ImagePlayground {
    /// Creates a processor with no previous frame.
    pub fn new() -> Self {
        Self::default()
    }

    /// Forgets the previous frame (e.g. after switching camera or loading a photo).
    pub fn reset(&mut self) {
        self.previous = None;
    }

    /// Runs `operation` on a packed RGBA8 frame and remembers its luma as the
    /// previous frame for the next call.
    pub fn process(
        &mut self,
        rgba: &[u8],
        width: usize,
        height: usize,
        operation: ImageOperation,
    ) -> WebResult<ImagePlaygroundOutput> {
        validate_frame(rgba, width, height)?;
        let gray = to_gray(rgba, width, height)?;
        let previous = self
            .previous
            .take()
            .filter(|previous| previous.width() == width && previous.height() == height);
        let result = run(rgba, &gray, previous.as_ref(), width, height, operation);
        self.previous = Some(gray);
        result
    }
}

fn validate_frame(rgba: &[u8], width: usize, height: usize) -> WebResult<()> {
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
    Ok(())
}

fn run(
    rgba: &[u8],
    gray: &Image<u8, 1>,
    previous: Option<&Image<u8, 1>>,
    width: usize,
    height: usize,
    operation: ImageOperation,
) -> WebResult<ImagePlaygroundOutput> {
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
        ImageOperation::Grayscale => from_gray(gray),
        ImageOperation::Equalize => from_gray(&equalize_histogram(gray.view()).map_err(vision)?),
        ImageOperation::Clahe { clip_limit, tiles } => {
            from_gray(&clahe(gray.view(), clip_limit, tiles, tiles).map_err(vision)?)
        }
        ImageOperation::Canny { low, high } => {
            let options = CannyOptions {
                low_threshold: low,
                high_threshold: high,
                ..CannyOptions::default()
            };
            from_gray(&canny(gray.view(), options).map_err(vision)?)
        }
        ImageOperation::Sobel => {
            let magnitude = sobel_l1_magnitude_u8(gray.view(), border1).map_err(vision)?;
            let values: Vec<f32> = magnitude.as_slice().iter().map(|&v| f32::from(v)).collect();
            from_luma_values(&normalize(&values))
        }
        ImageOperation::Laplacian => {
            let response = laplacian(gray.view(), 3, 1.0, 0.0, border1).map_err(vision)?;
            let values: Vec<f32> = response.as_slice().iter().map(|v| v.abs()).collect();
            from_luma_values(&normalize(&values))
        }
        ImageOperation::Otsu => {
            let (selected, binary) =
                otsu_threshold_u8(gray.view(), 255, ThresholdType::Binary).map_err(vision)?;
            scalar = f64::from(selected);
            from_gray(&binary)
        }
        ImageOperation::AdaptiveThreshold { block, c } => from_gray(
            &adaptive_threshold(
                gray.view(),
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
                MorphologyKind::TopHat => {
                    morphology_ex(gray.view(), MorphologyOperation::TopHat, &element, 1, border1)
                }
                MorphologyKind::BlackHat => {
                    morphology_ex(gray.view(), MorphologyOperation::BlackHat, &element, 1, border1)
                }
            }
            .map_err(vision)?;
            from_gray(&result)
        }
        ImageOperation::Orb { max_features, fast_threshold } => {
            let options = OrbOptions { max_features, fast_threshold, ..OrbOptions::default() };
            let features = detect_and_describe_orb(gray.view(), options).map_err(vision)?;
            keypoints = features.keypoints().iter().map(|&k| keypoint(k)).collect();
            scalar = keypoints.len() as f64;
            rgba.to_vec()
        }
        ImageOperation::Fast { threshold } => {
            let options = FastOptions { threshold, nonmax_suppression: true };
            let corners = detect_fast(gray.view(), options).map_err(vision)?;
            keypoints = corners.into_iter().map(keypoint).collect();
            scalar = keypoints.len() as f64;
            rgba.to_vec()
        }
        ImageOperation::Invert => {
            rgba.chunks_exact(4).flat_map(|p| [255 - p[0], 255 - p[1], 255 - p[2], 255]).collect()
        }
        ImageOperation::Hue => {
            let hsv = rgb_to_hsv(to_rgb(rgba, width, height)?.view()).map_err(vision)?;
            hsv.as_slice()
                .chunks_exact(3)
                .zip(gray.as_slice())
                .flat_map(|(hsv, &luma)| {
                    if hsv[1] < 40 || hsv[2] < 40 {
                        [luma / 3, luma / 3, luma / 3, 255]
                    } else {
                        let [r, g, b] = hue_color(f32::from(hsv[0]) * 2.0, 1.0);
                        [r, g, b, 255]
                    }
                })
                .collect()
        }
        ImageOperation::WhiteBalance => {
            from_rgb(gray_world_white_balance(to_rgb(rgba, width, height)?.view()).map_err(vision)?)
        }
        ImageOperation::BoxBlur { size } => from_rgb(
            box_blur(to_rgb(rgba, width, height)?.view(), size, size, border3).map_err(vision)?,
        ),
        ImageOperation::Sharpen { amount } => {
            let a = -amount;
            let kernel =
                Kernel2D::try_new(3, 3, vec![0.0, a, 0.0, a, 1.0 + 4.0 * amount, a, 0.0, a, 0.0])
                    .map_err(vision)?;
            from_rgb(
                filter2d(to_rgb(rgba, width, height)?.view(), &kernel, 0.0, border3)
                    .map_err(vision)?,
            )
        }
        ImageOperation::Emboss => {
            let kernel =
                Kernel2D::try_new(3, 3, vec![-2.0, -1.0, 0.0, -1.0, 0.0, 1.0, 0.0, 1.0, 2.0])
                    .map_err(vision)?;
            from_gray(&filter2d(gray.view(), &kernel, 128.0, border1).map_err(vision)?)
        }
        ImageOperation::Pixelate { block } => pixelate(rgba, width, height, block),
        ImageOperation::Cartoon { levels, edge } => {
            let rgb = to_rgb(rgba, width, height)?;
            let smooth = gaussian_blur(rgb.view(), 5, 5, 1.2, 1.2, border3).map_err(vision)?;
            let softened = median_blur(gray.view(), 3, border1).map_err(vision)?;
            let outlines = adaptive_threshold(
                softened.view(),
                255,
                AdaptiveThresholdMethod::Mean,
                ThresholdType::Binary,
                9,
                edge,
                border1,
            )
            .map_err(vision)?;
            let step = 255.0 / (levels - 1) as f32;
            let posterize = |v: u8| ((f32::from(v) / step).round() * step).clamp(0.0, 255.0) as u8;
            smooth
                .as_slice()
                .chunks_exact(3)
                .zip(outlines.as_slice())
                .flat_map(|(p, &keep)| {
                    if keep == 0 {
                        [20, 20, 28, 255]
                    } else {
                        [posterize(p[0]), posterize(p[1]), posterize(p[2]), 255]
                    }
                })
                .collect()
        }
        ImageOperation::Scharr => {
            let gx = scharr(gray.view(), 1, 0, 1.0, 0.0, border1).map_err(vision)?;
            let gy = scharr(gray.view(), 0, 1, 1.0, 0.0, border1).map_err(vision)?;
            let values: Vec<f32> =
                gx.as_slice().iter().zip(gy.as_slice()).map(|(x, y)| x.hypot(*y)).collect();
            from_luma_values(&normalize(&values))
        }
        ImageOperation::Harris { max_corners } => {
            let options = HarrisOptions {
                selection: corner_selection(max_corners),
                ..HarrisOptions::default()
            };
            let corners = detect_harris(gray.view(), options).map_err(vision)?;
            keypoints = corners.into_iter().map(corner).collect();
            scalar = keypoints.len() as f64;
            rgba.to_vec()
        }
        ImageOperation::ShiTomasi { max_corners } => {
            let options = ShiTomasiOptions { selection: corner_selection(max_corners) };
            let corners = detect_shi_tomasi(gray.view(), options).map_err(vision)?;
            keypoints = corners.into_iter().map(corner).collect();
            scalar = keypoints.len() as f64;
            rgba.to_vec()
        }
        ImageOperation::DistanceTransform => {
            let (_, mask) = otsu_mask(gray)?;
            let has_background = mask.contains(&0);
            let distances = if has_background {
                let mask = BinaryMask::try_new(width, height, mask).map_err(vision)?;
                distance_transform_edt(&mask).map_err(vision)?.as_slice().to_vec()
            } else {
                vec![0.0; width * height]
            };
            let max = distances.iter().copied().fold(0.0_f32, f32::max);
            distances
                .iter()
                .flat_map(|&d| {
                    if d <= 0.0 {
                        [0, 0, 0, 255]
                    } else {
                        let [r, g, b] = heat_color(d / max.max(1.0));
                        [r, g, b, 255]
                    }
                })
                .collect()
        }
        ImageOperation::Components => {
            let (_, mask) = otsu_mask(gray)?;
            let labeled = connected_components_u8(width, height, &mask, Connectivity::Eight)
                .map_err(vision)?;
            scalar = labeled.components.len() as f64;
            labeled
                .labels
                .as_slice()
                .iter()
                .flat_map(|&label| {
                    if label == 0 {
                        [0, 0, 0, 255]
                    } else {
                        // Golden-angle hues keep neighboring labels distinct.
                        let [r, g, b] = hue_color((label as f32 * 137.508) % 360.0, 0.9);
                        [r, g, b, 255]
                    }
                })
                .collect()
        }
        ImageOperation::Contours => {
            let (_, mask) = otsu_mask(gray)?;
            let mask = BinaryMask::try_new(width, height, mask).map_err(vision)?;
            let mut out = rgba.to_vec();
            let mut drawn = 0;
            for (index, contour) in
                find_contours(&mask).iter().filter(|c| c.points.len() >= 12).enumerate()
            {
                let color = hue_color((index as f32 * 137.508) % 360.0, 1.0);
                let points = &contour.points;
                for (i, a) in points.iter().enumerate() {
                    let b = points[(i + 1) % points.len()];
                    draw_line(&mut out, width, height, *a, b, color);
                }
                drawn += 1;
            }
            scalar = f64::from(drawn);
            out
        }
        ImageOperation::Motion { threshold } => {
            let moving: Vec<u8> = match previous {
                Some(previous) => gray
                    .as_slice()
                    .iter()
                    .zip(previous.as_slice())
                    .map(|(&a, &b)| if a.abs_diff(b) >= threshold { 255 } else { 0 })
                    .collect(),
                None => vec![0; width * height],
            };
            let moving = Image::<u8, 1>::try_new(width, height, moving).map_err(image)?;
            let element =
                StructuringElement::try_new(MorphologyShape::Ellipse, 3, 3).map_err(vision)?;
            let moving =
                morphology_ex(moving.view(), MorphologyOperation::Open, &element, 1, border1)
                    .map_err(vision)?;
            let count = moving.as_slice().iter().filter(|&&v| v != 0).count();
            scalar = 100.0 * count as f64 / (width * height) as f64;
            rgba.chunks_exact(4)
                .zip(moving.as_slice())
                .flat_map(|(p, &m)| {
                    if m != 0 {
                        [255, 40, 60, 255]
                    } else {
                        [p[0] / 3, p[1] / 3, p[2] / 3, 255]
                    }
                })
                .collect()
        }
        ImageOperation::OpticalFlow { search } => {
            let (out, moving) = optical_flow(gray, previous, width, height, search)?;
            scalar = moving;
            out
        }
    };
    Ok(ImagePlaygroundOutput { rgba: rgba_out, keypoints, scalar })
}

fn corner_selection(max_corners: usize) -> CornerSelectionOptions {
    CornerSelectionOptions {
        max_corners,
        quality_level: 0.01,
        min_distance: 8.0,
        ..CornerSelectionOptions::default()
    }
}

/// Corner detectors report no scale; give them a fixed display radius.
fn corner(k: Keypoint2) -> [f32; 4] {
    [k.x(), k.y(), 10.0, f32::NAN]
}

/// Otsu threshold and a `0`/`1` foreground mask of the bright side.
fn otsu_mask(gray: &Image<u8, 1>) -> WebResult<(u8, Vec<u8>)> {
    let (selected, binary) =
        otsu_threshold_u8(gray.view(), 1, ThresholdType::Binary).map_err(vision)?;
    Ok((selected, binary.as_slice().to_vec()))
}

fn pixelate(rgba: &[u8], width: usize, height: usize, block: usize) -> Vec<u8> {
    let mut out = vec![255; rgba.len()];
    for by in (0..height).step_by(block) {
        for bx in (0..width).step_by(block) {
            let (x1, y1) = ((bx + block).min(width), (by + block).min(height));
            let mut sum = [0_u32; 3];
            for y in by..y1 {
                for x in bx..x1 {
                    let p = &rgba[(y * width + x) * 4..];
                    for c in 0..3 {
                        sum[c] += u32::from(p[c]);
                    }
                }
            }
            let n = ((x1 - bx) * (y1 - by)) as u32;
            let mean = sum.map(|v| ((v + n / 2) / n) as u8);
            for y in by..y1 {
                for x in bx..x1 {
                    out[(y * width + x) * 4..][..3].copy_from_slice(&mean);
                }
            }
        }
    }
    out
}

/// Dense flow on a quarter-resolution pyramid level, shown as direction-colored
/// motion over the dimmed frame with arrows on a coarse grid. Returns the
/// frame and the percentage of grid cells with valid non-zero motion.
fn optical_flow(
    gray: &Image<u8, 1>,
    previous: Option<&Image<u8, 1>>,
    width: usize,
    height: usize,
    search: usize,
) -> WebResult<(Vec<u8>, f64)> {
    let mut out: Vec<u8> =
        gray.as_slice().iter().flat_map(|&v| [v / 3, v / 3, v / 3, 255]).collect();
    let Some(previous) = previous else {
        return Ok((out, 0.0));
    };
    let border = BorderMode::<u8, 1>::Reflect101;
    let quarter = |image: &Image<u8, 1>| -> WebResult<Image<u8, 1>> {
        let half = pyr_down(image.view(), border).map_err(vision)?;
        pyr_down(half.view(), border).map_err(vision)
    };
    let (prev_small, next_small) = (quarter(previous)?, quarter(gray)?);
    let options =
        DenseFlowOptions { block_radius: 2, search_radius: search, minimum_improvement: 400 };
    let (sw, sh) = (next_small.width(), next_small.height());
    if sw <= 2 * (2 + search) || sh <= 2 * (2 + search) {
        return Ok((out, 0.0));
    }
    let flow =
        dense_flow_block_match(prev_small.view(), next_small.view(), options).map_err(vision)?;
    let flow = flow.image().as_slice();
    let at = |x: usize, y: usize| {
        let i = (y.min(sh - 1) * sw + x.min(sw - 1)) * 2;
        (flow[i], flow[i + 1])
    };
    for y in 0..height {
        for x in 0..width {
            let (dx, dy) = at(x / 4, y / 4);
            let magnitude = dx.hypot(dy);
            if magnitude.is_finite() && magnitude > 0.0 {
                let strength = (magnitude / search as f32).min(1.0);
                let [r, g, b] = hue_color(dy.atan2(dx).to_degrees().rem_euclid(360.0), 1.0);
                let p = &mut out[(y * width + x) * 4..][..3];
                let mix = 0.3 + 0.6 * strength;
                for (channel, color) in p.iter_mut().zip([r, g, b]) {
                    *channel = (f32::from(*channel) * (1.0 - mix) + f32::from(color) * mix) as u8;
                }
            }
        }
    }
    let (mut cells, mut moving) = (0_usize, 0_usize);
    for sy in (3..sh).step_by(6) {
        for sx in (3..sw).step_by(6) {
            cells += 1;
            let (dx, dy) = at(sx, sy);
            if dx.is_finite() && dy.is_finite() && (dx != 0.0 || dy != 0.0) {
                moving += 1;
                let from = [(sx * 4) as i32, (sy * 4) as i32];
                let to = [from[0] + (dx * 5.0) as i32, from[1] + (dy * 5.0) as i32];
                draw_line(&mut out, width, height, from, to, [255, 255, 255]);
            }
        }
    }
    Ok((out, if cells == 0 { 0.0 } else { 100.0 * moving as f64 / cells as f64 }))
}

/// Fully saturated color for `hue` degrees at brightness `value` in `0..=1`.
fn hue_color(hue: f32, value: f32) -> [u8; 3] {
    let h = hue.rem_euclid(360.0) / 60.0;
    let x = 1.0 - (h % 2.0 - 1.0).abs();
    let (r, g, b) = match h as u32 {
        0 => (1.0, x, 0.0),
        1 => (x, 1.0, 0.0),
        2 => (0.0, 1.0, x),
        3 => (0.0, x, 1.0),
        4 => (x, 0.0, 1.0),
        _ => (1.0, 0.0, x),
    };
    [r, g, b].map(|c| (c * value * 255.0).round() as u8)
}

/// Dark-blue → cyan → yellow → red ramp for `t` in `0..=1`.
fn heat_color(t: f32) -> [u8; 3] {
    const STOPS: [[f32; 3]; 5] = [
        [20.0, 20.0, 90.0],
        [30.0, 110.0, 230.0],
        [40.0, 220.0, 200.0],
        [250.0, 220.0, 60.0],
        [230.0, 40.0, 40.0],
    ];
    let t = t.clamp(0.0, 1.0) * (STOPS.len() - 1) as f32;
    let i = (t as usize).min(STOPS.len() - 2);
    let f = t - i as f32;
    [0, 1, 2].map(|c| (STOPS[i][c] * (1.0 - f) + STOPS[i + 1][c] * f).round() as u8)
}

/// Bresenham line clipped to the frame.
fn draw_line(
    rgba: &mut [u8],
    width: usize,
    height: usize,
    a: [i32; 2],
    b: [i32; 2],
    color: [u8; 3],
) {
    let (mut x, mut y) = (a[0], a[1]);
    let (dx, dy) = ((b[0] - x).abs(), -(b[1] - y).abs());
    let (sx, sy) = (if x < b[0] { 1 } else { -1 }, if y < b[1] { 1 } else { -1 });
    let mut error = dx + dy;
    loop {
        if x >= 0 && y >= 0 && (x as usize) < width && (y as usize) < height {
            rgba[(y as usize * width + x as usize) * 4..][..3].copy_from_slice(&color);
        }
        if x == b[0] && y == b[1] {
            break;
        }
        let e2 = 2 * error;
        if e2 >= dy {
            error += dy;
            x += sx;
        }
        if e2 <= dx {
            error += dx;
            y += sy;
        }
    }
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
            ("invert", [0.0; 3]),
            ("hue", [0.0; 3]),
            ("whitebalance", [0.0; 3]),
            ("box", [5.0, 0.0, 0.0]),
            ("sharpen", [1.0, 0.0, 0.0]),
            ("emboss", [0.0; 3]),
            ("pixelate", [8.0, 0.0, 0.0]),
            ("cartoon", [6.0, 5.0, 0.0]),
            ("scharr", [0.0; 3]),
            ("tophat", [7.0, 0.0, 0.0]),
            ("blackhat", [7.0, 0.0, 0.0]),
            ("harris", [100.0, 0.0, 0.0]),
            ("shitomasi", [100.0, 0.0, 0.0]),
            ("distance", [0.0; 3]),
            ("components", [0.0; 3]),
            ("contours", [0.0; 3]),
            ("motion", [20.0, 0.0, 0.0]),
            ("flow", [4.0, 0.0, 0.0]),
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
        assert!(ImageOperation::parse("sepia", [0.0; 3]).is_err());
        assert!(process_rgba(&rgba, width, height, ImageOperation::Pixelate { block: 1 }).is_err());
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

    #[test]
    fn analysis_counts_components_and_contours() {
        let (rgba, width, height) = test_frame();
        // Bright foreground: the square and the right half are two components.
        let components = process_rgba(&rgba, width, height, ImageOperation::Components).unwrap();
        assert_eq!(components.scalar, 2.0);
        assert_eq!(&components.rgba[..4], &[0, 0, 0, 255], "background stays black");
        let contours = process_rgba(&rgba, width, height, ImageOperation::Contours).unwrap();
        assert_eq!(contours.scalar, 2.0);
        let distance =
            process_rgba(&rgba, width, height, ImageOperation::DistanceTransform).unwrap();
        // Deep inside the bright half is farther from background than its border.
        let at = |x: usize, y: usize| distance.rgba[(y * width + x) * 4..][..3].to_vec();
        assert_ne!(at(48, 24), at(32, 24));
        let corners =
            process_rgba(&rgba, width, height, ImageOperation::Harris { max_corners: 50 }).unwrap();
        assert!(corners.scalar >= 1.0, "the square has corners");
    }

    #[test]
    fn temporal_operations_use_the_previous_frame() {
        let (width, height): (usize, usize) = (96, 80);
        // Textured frame and the same frame shifted right by 4 pixels.
        let frame = |shift: usize| -> Vec<u8> {
            (0..height)
                .flat_map(|y| {
                    (0..width).flat_map(move |x| {
                        let sx = (x + width - shift) % width;
                        let v = (((sx / 6) + (y / 6)) % 2 * 160 + (sx * 7 + y * 13) % 50) as u8;
                        [v, v, v, 255]
                    })
                })
                .collect()
        };
        let mut playground = ImagePlayground::new();
        let first = playground
            .process(&frame(0), width, height, ImageOperation::Motion { threshold: 20 })
            .unwrap();
        assert_eq!(first.scalar, 0.0, "no previous frame, no motion");
        let moved = playground
            .process(&frame(4), width, height, ImageOperation::Motion { threshold: 20 })
            .unwrap();
        assert!(moved.scalar > 5.0, "shifted texture moves: {}", moved.scalar);
        let flow = playground
            .process(&frame(8), width, height, ImageOperation::OpticalFlow { search: 4 })
            .unwrap();
        assert!(flow.scalar > 0.0, "flow finds motion: {}", flow.scalar);
        playground.reset();
        let still = playground
            .process(&frame(8), width, height, ImageOperation::Motion { threshold: 20 })
            .unwrap();
        assert_eq!(still.scalar, 0.0, "reset forgets the previous frame");
    }
}
