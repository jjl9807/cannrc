use cannrc::{Error, Runtime};

#[test]
#[ignore = "requires CANN and an accessible Ascend device"]
fn vector_add() -> Result<(), Box<dyn std::error::Error>> {
    let ordinal = match std::env::var("CANDLE_CANN_DEVICE") {
        Ok(value) => value.parse::<u32>()?,
        Err(std::env::VarError::NotPresent) => 0,
        Err(err) => return Err(err.into()),
    };
    let mut runtime = Runtime::init()?;
    assert!(matches!(Runtime::init(), Err(Error::AlreadyInitialized)));
    let count = runtime.device_count()?;
    assert!(
        ordinal < count,
        "device {ordinal} unavailable ({count} visible)"
    );
    assert!(matches!(
        runtime.open(count),
        Err(Error::InvalidDevice { ordinal, count: visible }) if ordinal == count && visible == count
    ));

    let device = runtime.open(ordinal)?;
    {
        let mut bytes = device.upload_bytes_with_capacity(&[0xa5; 400], 416)?;
        assert!(bytes.address().is_some());
        let mut tail = [0xff; 32];
        bytes.copy_to_host(384, &mut tail)?;
        assert_eq!(&tail[..16], &[0xa5; 16]);
        assert_eq!(&tail[16..], &[0; 16]);
        bytes.copy_from_host(384, &[0x5a; 32])?;
        bytes.zero_range(400..416)?;
        bytes.copy_to_host(384, &mut tail)?;
        assert_eq!(&tail[..16], &[0x5a; 16]);
        assert_eq!(&tail[16..], &[0; 16]);

        let empty = device.upload(&[])?;
        assert!(empty.to_vec()?.is_empty());
        assert!(empty.add(&empty)?.to_vec()?.is_empty());

        let lhs: Vec<f32> = (0..257).map(|i| i as f32 * 0.25 - 32.0).collect();
        let rhs: Vec<f32> = (0..257).map(|i| (i % 7) as f32 - 3.0).collect();
        let expected: Vec<f32> = lhs.iter().zip(&rhs).map(|(a, b)| a + b).collect();
        let a = device.upload(&lhs)?;
        let b = device.upload(&rhs)?;
        assert_eq!(a.to_vec()?, lhs);
        assert!(matches!(
            a.add(&empty),
            Err(Error::LengthMismatch { lhs: 257, rhs: 0 })
        ));
        assert!(matches!(
            a.add(&device.upload(&rhs[..256])?),
            Err(Error::LengthMismatch { lhs: 257, rhs: 256 })
        ));

        for _ in 0..3 {
            let sum = a.add(&b)?;
            assert_eq!(sum.to_vec()?, expected);
        }
        assert_eq!(a.to_vec()?, lhs);
        assert_eq!(b.to_vec()?, rhs);
    }
    device.close()?;
    runtime.close()?;
    assert!(matches!(Runtime::init(), Err(Error::AlreadyInitialized)));
    Ok(())
}
