use cannrc::{Error, Runtime, SharedBuffer, SharedDevice, TensorLayout};
use std::sync::OnceLock;

// A model cache can keep its tensors alive until process exit. This test runs in its own executable so that CANN teardown is part of the test result.
static RESIDENT: OnceLock<SharedBuffer> = OnceLock::new();

#[test]
#[ignore = "requires CANN and an accessible Ascend device"]
fn shared_device_at_exit() -> Result<(), Box<dyn std::error::Error>> {
    let ordinal = match std::env::var("CANDLE_CANN_DEVICE") {
        Ok(value) => value.parse::<u32>()?,
        Err(std::env::VarError::NotPresent) => 0,
        Err(err) => return Err(err.into()),
    };
    drop(SharedDevice::open(ordinal)?);
    let device = SharedDevice::open(ordinal)?;
    assert!(matches!(Runtime::init(), Err(Error::AlreadyInitialized)));
    {
        let empty = device.zeros(0)?;
        let product = empty.matmul(
            &empty,
            TensorLayout::new(&[2, 0], &[0, 1], 0)?,
            TensorLayout::new(&[0, 3], &[3, 1], 0)?,
        )?;
        assert_eq!(product.to_vec()?, [0.; 6]);
    }
    let mut buffer = device.upload(vec![1., 2., 3., 4.])?;
    drop(device);
    assert!(matches!(
        buffer.zero_range(3..5),
        Err(Error::InvalidRange { .. })
    ));
    buffer.zero_range(1..3)?;
    assert_eq!(buffer.to_vec()?, [1., 0., 0., 4.]);
    let pair = |offset| TensorLayout::new(&[2], &[1], offset);
    assert!(matches!(
        buffer.relu(pair(3)?),
        Err(Error::InvalidLayout(_))
    ));
    assert!(matches!(
        buffer.add(&buffer, pair(0)?, pair(3)?),
        Err(Error::InvalidLayout(_))
    ));
    assert!(matches!(
        buffer.add(&buffer, pair(0)?, TensorLayout::new(&[1, 2], &[2, 1], 0)?),
        Err(Error::InvalidLayout(_))
    ));
    let sum = buffer.add(&buffer, pair(0)?, pair(2)?)?;
    assert_eq!(sum.to_vec()?, [1., 4.]);
    RESIDENT.set(sum).unwrap();
    Ok(())
}
