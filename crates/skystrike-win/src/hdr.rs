use half::f16;

/// 65,536-entry lookup table converting linear scRGB FP16 channels directly into 8-bit sRGB.
/// Keeps `f16` decoding and `powf(1/2.4)` completely out of the per-pixel frame loop.
pub struct SdrLookup(Box<[u8; 65536]>);

impl SdrLookup {
    /// Builds the FP16 -> sRGB LUT normalized to `sdr_white_scale` (`sdr_white_nits / 80.0`).
    pub fn new(sdr_white_scale: f32) -> Self {
        let white = sdr_white_scale.max(0.5);
        let mut table = Box::new([0u8; 65536]);
        for bits in 0..=u16::MAX {
            let linear = (f16::from_bits(bits).to_f32() / white).clamp(0.0, 1.0);
            let srgb = if linear <= 0.0031308 {
                12.92 * linear
            } else {
                1.055 * linear.powf(1.0 / 2.4) - 0.055
            };
            table[usize::from(bits)] = (srgb * 255.0).round() as u8;
        }
        Self(table)
    }

    /// Converts one row of `RGBA16F` (8 bytes/px) into `BGRA8` (4 bytes/px).
    pub fn convert_row(&self, rgba16f: &[u8], bgra8: &mut [u8]) {
        let channel = |lo: u8, hi: u8| self.0[usize::from(u16::from_le_bytes([lo, hi]))];
        for (src, dst) in rgba16f
            .as_chunks::<8>()
            .0
            .iter()
            .zip(bgra8.as_chunks_mut::<4>().0.iter_mut())
        {
            dst[0] = channel(src[4], src[5]); // B
            dst[1] = channel(src[2], src[3]); // G
            dst[2] = channel(src[0], src[1]); // R
            dst[3] = 255;
        }
    }
}

/// Queries Windows DisplayConfig `SDRWhiteLevel` (thousandths of 80 nits) for a GDI display name.
#[cfg(windows)]
pub fn query_sdr_white_scale(device_name: &[u16; 32]) -> Option<f32> {
    use windows::Win32::Devices::Display::{
        DISPLAYCONFIG_DEVICE_INFO_GET_SDR_WHITE_LEVEL, DISPLAYCONFIG_DEVICE_INFO_GET_SOURCE_NAME,
        DISPLAYCONFIG_DEVICE_INFO_HEADER, DISPLAYCONFIG_MODE_INFO, DISPLAYCONFIG_PATH_INFO,
        DISPLAYCONFIG_SDR_WHITE_LEVEL, DISPLAYCONFIG_SOURCE_DEVICE_NAME,
        DisplayConfigGetDeviceInfo, GetDisplayConfigBufferSizes, QDC_ONLY_ACTIVE_PATHS,
        QueryDisplayConfig,
    };

    let (mut n_paths, mut n_modes) = (0u32, 0u32);
    if unsafe { GetDisplayConfigBufferSizes(QDC_ONLY_ACTIVE_PATHS, &mut n_paths, &mut n_modes) }
        != windows::Win32::Foundation::ERROR_SUCCESS
    {
        return None;
    }
    let mut paths = vec![DISPLAYCONFIG_PATH_INFO::default(); n_paths as usize];
    let mut modes = vec![DISPLAYCONFIG_MODE_INFO::default(); n_modes as usize];
    if unsafe {
        QueryDisplayConfig(
            QDC_ONLY_ACTIVE_PATHS,
            &mut n_paths,
            paths.as_mut_ptr(),
            &mut n_modes,
            modes.as_mut_ptr(),
            None,
        )
    } != windows::Win32::Foundation::ERROR_SUCCESS
    {
        return None;
    }

    for path in paths.into_iter().take(n_paths as usize) {
        let mut source = DISPLAYCONFIG_SOURCE_DEVICE_NAME {
            header: DISPLAYCONFIG_DEVICE_INFO_HEADER {
                r#type: DISPLAYCONFIG_DEVICE_INFO_GET_SOURCE_NAME,
                size: std::mem::size_of::<DISPLAYCONFIG_SOURCE_DEVICE_NAME>() as u32,
                adapterId: path.sourceInfo.adapterId,
                id: path.sourceInfo.id,
            },
            ..Default::default()
        };
        if unsafe { DisplayConfigGetDeviceInfo(&mut source.header) } != 0
            || source.viewGdiDeviceName.split(|c| *c == 0).next()
                != device_name.split(|c| *c == 0).next()
        {
            continue;
        }
        let mut white = DISPLAYCONFIG_SDR_WHITE_LEVEL {
            header: DISPLAYCONFIG_DEVICE_INFO_HEADER {
                r#type: DISPLAYCONFIG_DEVICE_INFO_GET_SDR_WHITE_LEVEL,
                size: std::mem::size_of::<DISPLAYCONFIG_SDR_WHITE_LEVEL>() as u32,
                adapterId: path.targetInfo.adapterId,
                id: path.targetInfo.id,
            },
            ..Default::default()
        };
        if unsafe { DisplayConfigGetDeviceInfo(&mut white.header) } == 0 && white.SDRWhiteLevel > 0
        {
            return Some(white.SDRWhiteLevel as f32 / 1000.0);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scrgb_fp16_lut_maps_zero_one_and_clamps_highlights() {
        let lut = SdrLookup::new(1.0);
        let zero = f16::from_f32(0.0).to_le_bytes();
        let one = f16::from_f32(1.0).to_le_bytes();
        let bright = f16::from_f32(3.5).to_le_bytes();
        let alpha = f16::from_f32(1.0).to_le_bytes();

        let src = [
            one[0], one[1], zero[0], zero[1], bright[0], bright[1], alpha[0], alpha[1],
        ];
        let mut dst = [0u8; 4];
        lut.convert_row(&src, &mut dst);
        // R=255, G=0, B=255 (clamped highlight), A=255 -> BGRA [255, 0, 255, 255].
        assert_eq!(dst, [255, 0, 255, 255]);
    }
}
