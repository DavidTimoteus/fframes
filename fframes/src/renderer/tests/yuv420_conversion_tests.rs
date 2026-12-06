use crate::renderer::pix_fmt::{YuvMatrix, fill_yuv420_from_rgba_pixmap_base};

const MATRICES: [YuvMatrix; 2] = [YuvMatrix::Bt601, YuvMatrix::Bt709];

struct TestImage {
    width: i32,
    height: i32,
    rgba_pixels: Vec<u8>,
    y_pixels: Vec<u8>,
    cb_pixels: Vec<u8>,
    cr_pixels: Vec<u8>,
}

impl TestImage {
    fn new(width: i32, height: i32) -> Self {
        let frame_size = (width * height) as usize;
        Self {
            width,
            height,
            rgba_pixels: vec![0; frame_size * 4], // RGBA = 4 bytes per pixel
            y_pixels: vec![0; frame_size],
            cb_pixels: vec![0; frame_size / 4],
            cr_pixels: vec![0; frame_size / 4],
        }
    }

    fn with_solid_color(width: i32, height: i32, r: u8, g: u8, b: u8, a: u8) -> Self {
        let mut img = Self::new(width, height);
        for chunk in img.rgba_pixels.as_chunks_mut::<4>().0 {
            chunk[0] = r;
            chunk[1] = g;
            chunk[2] = b;
            chunk[3] = a;
        }
        img
    }

    fn random(width: i32, height: i32) -> Self {
        let mut img = Self::new(width, height);
        for chunk in img.rgba_pixels.as_chunks_mut::<4>().0 {
            chunk[0] = rand::random();
            chunk[1] = rand::random();
            chunk[2] = rand::random();
            chunk[3] = 255; // Alpha channel
        }
        img
    }

    fn create_test_patterns() -> Vec<Self> {
        vec![
            Self::with_solid_color(8, 8, 255, 0, 0, 255), // Pure red
            Self::with_solid_color(8, 24, 255, 0, 0, 255), // Pure red
            Self::with_solid_color(16, 16, 0, 255, 0, 255), // Pure green
            Self::with_solid_color(16, 16, 0, 0, 255, 255), // Pure blue
            Self::with_solid_color(16, 16, 255, 255, 255, 255), // White
            Self::with_solid_color(16, 16, 0, 0, 0, 255), // Black
            Self::with_solid_color(32, 24, 128, 128, 128, 255), // Gray
            Self::random(32, 24),
            Self::random(64, 48),
        ]
    }
}

struct YuvVerifyInput<'a> {
    rgba: &'a [u8],
    y: &'a [u8],
    cb: &'a [u8],
    cr: &'a [u8],
    width: usize,
    height: usize,
    y_linesize: usize,
    cb_linesize: usize,
    cr_linesize: usize,
}

fn verify_yuv_values(input: YuvVerifyInput) {
    for y_pos in 0..input.height {
        for x_pos in 0..input.width {
            let rgba_idx = (y_pos * input.width + x_pos) * 4;
            let y_idx = y_pos * input.y_linesize + x_pos;

            let r = input.rgba[rgba_idx];
            let g = input.rgba[rgba_idx + 1];
            let b = input.rgba[rgba_idx + 2];

            // Verify Y value using the same formula as in the implementation
            let expected_y = (16_i32
                + ((66 * i32::from(r) + 129 * i32::from(g) + 25 * i32::from(b) + 128) >> 8))
                as u8;
            assert_eq!(
                input.y[y_idx], expected_y,
                "Y mismatch at ({}, {}): expected {}, got {}",
                x_pos, y_pos, expected_y, input.y[y_idx]
            );

            // Check CB and CR only for even coordinates
            if y_pos % 2 == 0 && x_pos % 2 == 0 {
                let cb_idx = (y_pos / 2) * input.cb_linesize + (x_pos / 2);
                let cr_idx = (y_pos / 2) * input.cr_linesize + (x_pos / 2);

                let expected_cb = (128_i32
                    + (((-38 * i32::from(r)) - (74 * i32::from(g)) + (112 * i32::from(b))) >> 8))
                    as u8;
                let expected_cr = (128_i32
                    + (((112 * i32::from(r)) - (94 * i32::from(g)) - (18 * i32::from(b))) >> 8))
                    as u8;

                assert_eq!(
                    input.cb[cb_idx], expected_cb,
                    "Cb mismatch at ({}, {}): expected {}, got {}",
                    x_pos, y_pos, expected_cb, input.cb[cb_idx]
                );
                assert_eq!(
                    input.cr[cr_idx], expected_cr,
                    "Cr mismatch at ({}, {}): expected {}, got {}",
                    x_pos, y_pos, expected_cr, input.cr[cr_idx]
                );
            }
        }
    }
}

#[test]
fn yuv_base_implementation() {
    for test_image in TestImage::create_test_patterns() {
        let TestImage {
            width,
            height,
            rgba_pixels,
            mut y_pixels,
            mut cb_pixels,
            mut cr_pixels,
        } = test_image;

        fill_yuv420_from_rgba_pixmap_base(
            YuvMatrix::Bt601,
            width,
            height,
            width,     // y_linesize same as width for simplicity
            width / 2, // cb_linesize
            width / 2, // cr_linesize
            &rgba_pixels,
            y_pixels.as_mut_ptr(),
            cb_pixels.as_mut_ptr(),
            cr_pixels.as_mut_ptr(),
        );

        verify_yuv_values(YuvVerifyInput {
            rgba: &rgba_pixels,
            y: &y_pixels,
            cb: &cb_pixels,
            cr: &cr_pixels,
            width: width as usize,
            height: height as usize,
            y_linesize: width as usize,
            cb_linesize: (width / 2) as usize,
            cr_linesize: (width / 2) as usize,
        });
    }
}

#[test]
#[cfg(target_feature = "neon")]
fn yuv_neon_implementation() {
    use crate::pix_fmt::fill_yuv420_from_rgba_pixmap_accelerated;
    for test_image in TestImage::create_test_patterns() {
        let TestImage {
            width,
            height,
            rgba_pixels,
            mut y_pixels,
            mut cb_pixels,
            mut cr_pixels,
        } = test_image;

        unsafe {
            fill_yuv420_from_rgba_pixmap_accelerated(
                YuvMatrix::Bt601,
                width,
                height,
                width,     // y_linesize same as width for simplicity
                width / 2, // cb_linesize
                width / 2, // cr_linesize
                &rgba_pixels,
                y_pixels.as_mut_ptr(),
                cb_pixels.as_mut_ptr(),
                cr_pixels.as_mut_ptr(),
            );
        }

        verify_yuv_values(YuvVerifyInput {
            rgba: &rgba_pixels,
            y: &y_pixels,
            cb: &cb_pixels,
            cr: &cr_pixels,
            width: width as usize,
            height: height as usize,
            y_linesize: width as usize,
            cb_linesize: (width / 2) as usize,
            cr_linesize: (width / 2) as usize,
        });
    }
}

#[test]
#[cfg(target_feature = "neon")]
fn yuv_neon_matches_base() {
    use crate::pix_fmt::fill_yuv420_from_rgba_pixmap_accelerated;
    for (matrix, test_image) in MATRICES.into_iter().flat_map(|matrix| {
        TestImage::create_test_patterns()
            .into_iter()
            .map(move |image| (matrix, image))
    }) {
        let TestImage {
            width,
            height,
            rgba_pixels,
            ..
        } = test_image;

        let mut y_pixels_base = vec![0u8; (width * height) as usize];
        let mut cb_pixels_base = vec![0u8; (width * height / 4) as usize];
        let mut cr_pixels_base = vec![0u8; (width * height / 4) as usize];

        let mut y_pixels_neon = y_pixels_base.clone();
        let mut cb_pixels_neon = cb_pixels_base.clone();
        let mut cr_pixels_neon = cr_pixels_base.clone();

        unsafe {
            // Run base implementation
            fill_yuv420_from_rgba_pixmap_base(
                matrix,
                width,
                height,
                width,
                width / 2,
                width / 2,
                &rgba_pixels,
                y_pixels_base.as_mut_ptr(),
                cb_pixels_base.as_mut_ptr(),
                cr_pixels_base.as_mut_ptr(),
            );

            // Run NEON implementation
            fill_yuv420_from_rgba_pixmap_accelerated(
                matrix,
                width,
                height,
                width,
                width / 2,
                width / 2,
                &rgba_pixels,
                y_pixels_neon.as_mut_ptr(),
                cb_pixels_neon.as_mut_ptr(),
                cr_pixels_neon.as_mut_ptr(),
            );
        }

        // Compare results
        assert_eq!(y_pixels_base, y_pixels_neon, "Y planes differ ({matrix:?})");
        assert_eq!(
            cb_pixels_base, cb_pixels_neon,
            "Cb planes differ ({matrix:?})"
        );
        assert_eq!(
            cr_pixels_base, cr_pixels_neon,
            "Cr planes differ ({matrix:?})"
        );
    }
}

#[test]
#[cfg(target_feature = "neon")]
fn yuv_neon_matches_base_with_padded_linesize() {
    use crate::pix_fmt::fill_yuv420_from_rgba_pixmap_accelerated;
    for test_image in TestImage::create_test_patterns() {
        let TestImage {
            width,
            height,
            rgba_pixels,
            ..
        } = test_image;

        // Create buffers with padding (linesize > width)
        let y_linesize = (width + 32) & !15; // Align to 16 bytes with some padding
        let uv_linesize = (width / 2 + 16) & !7; // Align to 8 bytes with some padding

        let y_buffer_size = y_linesize as usize * height as usize;
        let uv_buffer_size = uv_linesize as usize * (height as usize / 2);

        let mut y_pixels_base = vec![0u8; y_buffer_size];
        let mut cb_pixels_base = vec![0u8; uv_buffer_size];
        let mut cr_pixels_base = vec![0u8; uv_buffer_size];

        let mut y_pixels_neon = vec![0u8; y_buffer_size];
        let mut cb_pixels_neon = vec![0u8; uv_buffer_size];
        let mut cr_pixels_neon = vec![0u8; uv_buffer_size];

        unsafe {
            // Run base implementation
            fill_yuv420_from_rgba_pixmap_base(
                YuvMatrix::Bt601,
                width,
                height,
                y_linesize,
                uv_linesize,
                uv_linesize,
                &rgba_pixels,
                y_pixels_base.as_mut_ptr(),
                cb_pixels_base.as_mut_ptr(),
                cr_pixels_base.as_mut_ptr(),
            );

            // Run NEON implementation
            fill_yuv420_from_rgba_pixmap_accelerated(
                YuvMatrix::Bt601,
                width,
                height,
                y_linesize,
                uv_linesize,
                uv_linesize,
                &rgba_pixels,
                y_pixels_neon.as_mut_ptr(),
                cb_pixels_neon.as_mut_ptr(),
                cr_pixels_neon.as_mut_ptr(),
            );
        }

        // Compare results
        assert_eq!(y_pixels_base, y_pixels_neon, "Y planes differ");
        assert_eq!(cb_pixels_base, cb_pixels_neon, "Cb planes differ");
        assert_eq!(cr_pixels_base, cr_pixels_neon, "Cr planes differ");
    }
}

type ConvertFn = unsafe fn(YuvMatrix, i32, i32, i32, i32, i32, &[u8], *mut u8, *mut u8, *mut u8);

/// BT.601 limited range: players map Y 16 to black and 235 to white. Writing
/// full-range values into an untagged limited stream crushes shadows.
#[test]
fn yuv_uses_limited_range_levels() {
    use crate::renderer::pix_fmt::fill_yuv420_from_rgba_pixmap_accelerated;

    for (rgb, expected_y) in [(0u8, 16u8), (255, 235)] {
        let TestImage {
            width,
            height,
            rgba_pixels,
            mut y_pixels,
            mut cb_pixels,
            mut cr_pixels,
        } = TestImage::with_solid_color(16, 16, rgb, rgb, rgb, 255);

        for accelerated in [false, true] {
            let convert: ConvertFn = if accelerated {
                fill_yuv420_from_rgba_pixmap_accelerated
            } else {
                fill_yuv420_from_rgba_pixmap_base
            };
            unsafe {
                convert(
                    YuvMatrix::Bt601,
                    width,
                    height,
                    width,
                    width / 2,
                    width / 2,
                    &rgba_pixels,
                    y_pixels.as_mut_ptr(),
                    cb_pixels.as_mut_ptr(),
                    cr_pixels.as_mut_ptr(),
                );
            }

            assert!(
                y_pixels.iter().all(|&y| y == expected_y),
                "{rgb}: {y_pixels:?}"
            );
            assert!(cb_pixels.iter().all(|&c| c == 128), "{rgb}: {cb_pixels:?}");
            assert!(cr_pixels.iter().all(|&c| c == 128), "{rgb}: {cr_pixels:?}");
        }
    }
}

/// Every matrix converts close to its definition (limited range, Kr and Kb of ITU-R BT.601
/// and BT.709), so a player decoding by the stream's tag gets the colors back: Y within one
/// code value, Cb and Cr within two (the converters floor them).
#[test]
fn yuv_follows_the_matrix_definition() {
    for matrix in MATRICES {
        let (kr, kb) = match matrix {
            YuvMatrix::Bt601 => (0.299, 0.114),
            YuvMatrix::Bt709 => (0.2126, 0.0722),
        };
        let kg = 1. - kr - kb;
        for test_image in TestImage::create_test_patterns() {
            let TestImage {
                width,
                height,
                rgba_pixels,
                mut y_pixels,
                mut cb_pixels,
                mut cr_pixels,
            } = test_image;
            fill_yuv420_from_rgba_pixmap_base(
                matrix,
                width,
                height,
                width,
                width / 2,
                width / 2,
                &rgba_pixels,
                y_pixels.as_mut_ptr(),
                cb_pixels.as_mut_ptr(),
                cr_pixels.as_mut_ptr(),
            );

            for (i, rgba) in rgba_pixels.as_chunks::<4>().0.iter().enumerate() {
                let [r, g, b] = [rgba[0], rgba[1], rgba[2]].map(|c| f64::from(c) / 255.);
                let luma = kr * r + kg * g + kb * b;
                let near = |actual: u8, exact: f64, plane: &str| {
                    let tolerance = if plane == "Y" { 1. } else { 2. };
                    assert!(
                        (f64::from(actual) - exact).abs() <= tolerance,
                        "{matrix:?} {plane} of {rgba:?}: {actual}, exact {exact:.2}"
                    );
                };
                near(y_pixels[i], 16. + 219. * luma, "Y");

                let (x, y) = (i % width as usize, i / width as usize);
                if x % 2 == 0 && y % 2 == 0 {
                    let chroma = (y / 2) * (width as usize / 2) + x / 2;
                    near(
                        cb_pixels[chroma],
                        128. + 224. * (b - luma) / (2. * (1. - kb)),
                        "Cb",
                    );
                    near(
                        cr_pixels[chroma],
                        128. + 224. * (r - luma) / (2. * (1. - kr)),
                        "Cr",
                    );
                }
            }
        }
    }
}

fn mean_abs_diff(a: &[u8], b: &[u8]) -> f64 {
    assert_eq!(a.len(), b.len());
    let sum: u64 = a
        .iter()
        .zip(b.iter())
        .map(|(x, y)| u64::from((i32::from(*x) - i32::from(*y)).unsigned_abs()))
        .sum();
    sum as f64 / a.len() as f64
}

/// yuvutils-rs (jalur `accelerated` non-NEON, `ClipVid` §8.5) harus dekat
/// dengan konverter skalar — dengan satu pengecualian prinsipil:
/// chroma. Skalar mengambil piksel kiri-atas tiap blok 2x2, yuvutils
/// merata-rata blok itu (seperti swscale/ffmpeg) — jadi pada konten
/// frekuensi-tinggi (noise acak) Cb/Cr KEDUA jalur memang berbeda
/// jauh, dan itu BUKAN regresi: yuvutils justru lebih dekat ke
/// swscale (diukur di tes paritas `ClipVid`: Cb/Cr vs swscale 0,09/0,11
/// vs skalar 0,29/0,32). Karena itu pada warna SOLID (sampling tidak
/// berpengaruh) ambang yang dipakai < 1,5, bukan < 0,5: bobot integer
/// skalar vs matriks eksak 15-bit yuvutils bisa berselisih 1 LSB pada
/// warna jenuh (merah murni BT.601: Y 82 vs 81, Cr 240 vs 239;
/// matriks eksak Cr 237,5 — tabel integer standar sendiri ~2,5 dari
/// eksak di warna ini). Pada frame nyata (paritas `ClipVid`) Y tetap
/// 0,04–0,08 dan Cb/Cr 0,13–0,37, jauh di bawah 0,5. Pada pola acak,
/// Cb/Cr hanya dicek tetap dalam limited range.
/// Hanya di non-NEON: di aarch64 jalur `accelerated` adalah asm NEON,
/// bukan yuvutils.
#[test]
#[cfg(not(target_feature = "neon"))]
fn yuv_yuvutils_matches_base_within_tolerance() {
    use crate::pix_fmt::fill_yuv420_from_rgba_pixmap_accelerated;
    let solids = [
        TestImage::with_solid_color(8, 8, 255, 0, 0, 255),
        TestImage::with_solid_color(16, 16, 0, 255, 0, 255),
        TestImage::with_solid_color(16, 16, 0, 0, 255, 255),
        TestImage::with_solid_color(16, 16, 255, 255, 255, 255),
        TestImage::with_solid_color(16, 16, 0, 0, 0, 255),
        TestImage::with_solid_color(32, 24, 128, 128, 128, 255),
        TestImage::with_solid_color(32, 24, 200, 30, 90, 255),
    ];
    for matrix in MATRICES {
        for test_image in solids
            .iter()
            .chain([TestImage::random(32, 24), TestImage::random(64, 48)].iter())
        {
            let TestImage {
                width,
                height,
                rgba_pixels,
                ..
            } = test_image;

            let mut y_base = vec![0u8; (width * height) as usize];
            let mut cb_base = vec![0u8; (width * height / 4) as usize];
            let mut cr_base = vec![0u8; (width * height / 4) as usize];
            let mut y_simd = y_base.clone();
            let mut cb_simd = cb_base.clone();
            let mut cr_simd = cr_base.clone();

            unsafe {
                fill_yuv420_from_rgba_pixmap_base(
                    matrix,
                    *width,
                    *height,
                    *width,
                    width / 2,
                    width / 2,
                    rgba_pixels,
                    y_base.as_mut_ptr(),
                    cb_base.as_mut_ptr(),
                    cr_base.as_mut_ptr(),
                );
                fill_yuv420_from_rgba_pixmap_accelerated(
                    matrix,
                    *width,
                    *height,
                    *width,
                    width / 2,
                    width / 2,
                    rgba_pixels,
                    y_simd.as_mut_ptr(),
                    cb_simd.as_mut_ptr(),
                    cr_simd.as_mut_ptr(),
                );
            }

            // Y: per-piksel di kedua jalur. Ambang 1,5 (bukan 0,5):
            // bobot integer skalar vs matriks eksak 15-bit yuvutils
            // bisa berselisih 1 LSB pada warna jenuh — contoh merah
            // murni BT.601: skalar Y=82 ((66*255+128)>>8), eksak
            // 81,48 → 81. Pada frame nyata (paritas ClipVid) Y tetap
            // 0,04–0,08, jauh di bawah 0,5.
            let dy = mean_abs_diff(&y_base, &y_simd);
            assert!(
                dy < 1.5,
                "{matrix:?} Y mean|diff| {dy:.4} >= 1,5 ({width}x{height})"
            );
            // Cb/Cr: ambang 1,5 juga untuk warna solid — tabel integer
            // 8-bit skalar vs matriks eksak 15-bit yuvutils berselisih
            // 1 LSB pada warna jenuh (merah murni BT.601: Cr skalar
            // 240 vs yuvutils 239; matriks eksak 237,5 — tabel integer
            // standar sendiri ~2,5 dari eksak di warna ini, jadi
            // selisih 1 antar-kedua-jalur adalah pembulatan, bukan
            // matriks/range yang salah). Pada pola acak, Cb/Cr hanya
            // dicek tetap dalam limited range (Y 16..=235,
            // Cb/Cr 16..=240 — sampling 2x2 vs kiri-atas memang
            // berbeda di noise).
            let is_solid = solids
                .iter()
                .any(|s| s.width == *width && s.height == *height && s.rgba_pixels == *rgba_pixels);
            for (plane, a, b) in [("Cb", &cb_base, &cb_simd), ("Cr", &cr_base, &cr_simd)] {
                if is_solid {
                    let d = mean_abs_diff(a, b);
                    assert!(
                        d < 1.5,
                        "{matrix:?} {plane} mean|diff| {d:.4} >= 1,5 ({width}x{height})"
                    );
                } else {
                    assert!(
                        b.iter().all(|v| (16..=240).contains(v)),
                        "{matrix:?} {plane} keluar limited range pada pola acak"
                    );
                }
            }
        }
    }
}

/// Dimensi ganjil tidak bisa masuk yuvutils-rs (yuv420 butuh genap):
/// jalur `accelerated` harus fallback ke skalar dan tetap benar.
#[test]
#[cfg(not(target_feature = "neon"))]
fn yuv_yuvutils_falls_back_on_odd_dimensions() {
    use crate::pix_fmt::fill_yuv420_from_rgba_pixmap_accelerated;
    let test_image = TestImage::random(13, 11);
    let TestImage {
        width,
        height,
        rgba_pixels,
        ..
    } = test_image;
    // Panjang plane persis seperti konverter (baris terakhir tanpa padding).
    let y_len = ((height - 1) * width + width) as usize;
    let (cw, ch) = ((width + 1) / 2, (height + 1) / 2);
    let c_len = ((ch - 1) * (width / 2 + 1) + cw) as usize;
    let mut y_base = vec![0u8; y_len];
    let mut cb_base = vec![0u8; c_len];
    let mut cr_base = vec![0u8; c_len];
    let mut y_simd = y_base.clone();
    let mut cb_simd = cb_base.clone();
    let mut cr_simd = cr_base.clone();
    unsafe {
        fill_yuv420_from_rgba_pixmap_base(
            YuvMatrix::Bt709,
            width,
            height,
            width,
            width / 2 + 1,
            width / 2 + 1,
            &rgba_pixels,
            y_base.as_mut_ptr(),
            cb_base.as_mut_ptr(),
            cr_base.as_mut_ptr(),
        );
        fill_yuv420_from_rgba_pixmap_accelerated(
            YuvMatrix::Bt709,
            width,
            height,
            width,
            width / 2 + 1,
            width / 2 + 1,
            &rgba_pixels,
            y_simd.as_mut_ptr(),
            cb_simd.as_mut_ptr(),
            cr_simd.as_mut_ptr(),
        );
    }
    assert_eq!(y_base, y_simd, "Y fallback ganjil berbeda");
    assert_eq!(cb_base, cb_simd, "Cb fallback ganjil berbeda");
    assert_eq!(cr_base, cr_simd, "Cr fallback ganjil berbeda");
}
