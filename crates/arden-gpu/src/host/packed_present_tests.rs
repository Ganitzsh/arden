use super::*;

/// A single plane in a sampleable packed RGB format no swap chain has
/// (R11G11B10_FLOAT, R9G9B9E5_SHAREDEXP) is shown, beside an RGBA8
/// control, across swap chain format changes. Every channel and
/// quadrant is checked, values above one included.
#[test]
fn packed_float_single_planes_are_presented() {
    let Some(host) = host() else {
        eprintln!("skipping packed-float present: no D3D12 device");
        return;
    };
    // SAFETY: plain adapter queries.
    let on_warp = unsafe {
        let own = host.device.GetAdapterLuid();
        warp_adapter()
            .and_then(|a| a.GetDesc())
            .is_ok_and(|d| (d.AdapterLuid.LowPart, d.AdapterLuid.HighPart) == (own.LowPart, own.HighPart))
    };
    eprintln!("host device on {}", if on_warp { "WARP" } else { "a hardware adapter" });
    const SIDE: u32 = 32;
    const BLACK: u32 = 0;
    const RGB9E5_EXPONENT: u32 = 18 << 27;
    // Four quadrants: (0.5, 2, 4), (4, 0.5, 2), (2, 4, 0.5), and black.
    // R11G11B10 has a five-bit exponent biased by 15; its 11-bit
    // channels have six fraction bits and its 10-bit channel five.
    let r11 = |r: u32, g: u32, b: u32| (r << 6) | (g << 17) | (b << 27);
    let rgb9e5 = |r: u32, g: u32, b: u32| r | (g << 9) | (b << 18) | RGB9E5_EXPONENT;
    // The FP16 swap chain's halves, alpha one.
    let expected: [[u16; 4]; 4] = [
        [0x3800, 0x4000, 0x4400, 0x3c00],
        [0x4400, 0x3800, 0x4000, 0x3c00],
        [0x4000, 0x4400, 0x3800, 0x3c00],
        [0x0000, 0x0000, 0x0000, 0x3c00],
    ];
    let quadrant = |x, y| usize::from(x >= SIDE / 2) + 2 * usize::from(y >= SIDE / 2);
    let list = host.new_list().unwrap();
    let upload = |format, quadrants: [u32; 4]| {
        let pitch = D3D12_TEXTURE_DATA_PITCH_ALIGNMENT;
        let (upload, data) = host.upload_buffer(u64::from(pitch * SIDE)).unwrap();
        let mut texture: Option<ID3D12Resource> = None;
        // SAFETY: a mapped upload buffer of pitch * SIDE bytes; a valid
        // single-mip texture; an open list; live resources.
        unsafe {
            for y in 0..SIDE {
                for x in 0..SIDE {
                    data.add((y * pitch + x * 4) as usize)
                        .cast::<u32>()
                        .write_unaligned(quadrants[quadrant(x, y)]);
                }
            }
            host.device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES {
                        Type: D3D12_HEAP_TYPE_DEFAULT,
                        ..Default::default()
                    },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                        Width: u64::from(SIDE),
                        Height: SIDE,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        Format: format,
                        SampleDesc: DXGI_SAMPLE_DESC {
                            Count: 1,
                            Quality: 0,
                        },
                        // Shader-resource use is allowed (no DENY flag).
                        ..Default::default()
                    },
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut texture,
                )
                .unwrap();
            let texture = texture.unwrap();
            crate::tail::note(&list.list, crate::tail::Kind::CopyTexture);
            list.list.CopyTextureRegion(
                &D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&texture),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
                },
                0,
                0,
                0,
                &D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&upload),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                            Offset: 0,
                            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                                Format: format,
                                Width: SIDE,
                                Height: SIDE,
                                Depth: 1,
                                RowPitch: pitch,
                            },
                        },
                    },
                },
                None,
            );
            (texture, upload)
        }
    };
    let (rgba8, rgba8_upload) = upload(DXGI_FORMAT_R8G8B8A8_UNORM, [0xff00_00ff; 4]);
    let (r11g11b10, r11_upload) = upload(
        DXGI_FORMAT_R11G11B10_FLOAT,
        [r11(14, 16, 17), r11(17, 14, 16), r11(16, 17, 14), BLACK],
    );
    let (rgb9e5_plane, rgb9e5_upload) = upload(
        DXGI_FORMAT_R9G9B9E5_SHAREDEXP,
        [rgb9e5(32, 128, 256), rgb9e5(256, 32, 128), rgb9e5(128, 256, 32), BLACK],
    );
    list.close();
    host.execute(&[&list]);
    drop((rgba8_upload, r11_upload, rgb9e5_upload));

    let state = D3D12_RESOURCE_STATE_COPY_DEST.0 as u32;
    let mut checked = 0;
    for (frame, (name, texture, output_format)) in [
        ("R8G8B8A8_UNORM", &rgba8, DXGI_FORMAT_R8G8B8A8_UNORM),
        ("R11G11B10_FLOAT", &r11g11b10, DXGI_FORMAT_R16G16B16A16_FLOAT),
        ("R9G9B9E5_SHAREDEXP", &rgb9e5_plane, DXGI_FORMAT_R16G16B16A16_FLOAT),
        ("R8G8B8A8_UNORM", &rgba8, DXGI_FORMAT_R8G8B8A8_UNORM),
        ("R9G9B9E5_SHAREDEXP", &rgb9e5_plane, DXGI_FORMAT_R16G16B16A16_FLOAT),
    ]
    .into_iter()
    .enumerate()
    {
        let (shown, seen) = present_seen::present(host, texture, state, 100 + frame as u64);
        eprintln!("frame {frame} ({name}): presented {shown:?}, read back {}", seen.is_some());
        assert!(shown.is_some(), "frame {frame} ({name}) was not presented");
        let (buffer, footprint) =
            seen.unwrap_or_else(|| panic!("frame {frame} ({name}): nothing reached the back buffer"));
        let layout = footprint.Footprint;
        assert_eq!(
            (layout.Width, layout.Height, layout.Format),
            (SIDE, SIDE, output_format),
            "frame {frame} ({name}): the back buffer's size and format"
        );
        let mut pixels = Vec::with_capacity((SIDE * SIDE) as usize);
        let mut mapped = std::ptr::null_mut();
        // SAFETY: the present's list has run; the footprint gives the row
        // pitch and offset of the RGBA8 or RGBA16F image in the buffer.
        unsafe {
            buffer.Map(0, None, Some(&mut mapped)).unwrap();
            let start = mapped.cast::<u8>().add(footprint.Offset as usize);
            for y in 0..SIDE {
                let row = start.add((y * layout.RowPitch) as usize);
                for x in 0..SIDE as usize {
                    pixels.push(if output_format == DXGI_FORMAT_R16G16B16A16_FLOAT {
                        row.cast::<[u16; 4]>().add(x).read_unaligned()
                    } else {
                        row.cast::<[u8; 4]>().add(x).read().map(u16::from)
                    });
                }
            }
            buffer.Unmap(0, None);
        }
        for (i, pixel) in pixels.into_iter().enumerate() {
            let (x, y) = (i as u32 % SIDE, i as u32 / SIDE);
            let reference = if output_format == DXGI_FORMAT_R16G16B16A16_FLOAT {
                expected[quadrant(x, y)]
            } else {
                [255, 0, 0, 255]
            };
            assert_eq!(pixel, reference, "frame {frame} ({name}) at ({x}, {y})");
            checked += 1;
        }
    }
    eprintln!("checked {checked} RGBA8 or FP16 pixels across five swap chain frames");
}
