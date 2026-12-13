use cannrc::Runtime;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let ordinal = args
        .next()
        .as_deref()
        .unwrap_or("0")
        .parse::<u32>()
        .map_err(|_| "expected a non-negative device ordinal")?;
    if args.next().is_some() {
        return Err("usage: vector_add [DEVICE_ID]".into());
    }

    let mut runtime = Runtime::init()?;
    let count = runtime.device_count()?;
    println!("Visible devices: {count}");
    let device = runtime.open(ordinal)?;
    println!("Selected device: {ordinal}");

    let lhs = [1.0, -2.5, 3.25, 0.0, -8.0];
    let rhs = [4.0, 0.5, -1.25, -3.0, 8.0];
    let result = {
        let a = device.upload(&lhs)?;
        let b = device.upload(&rhs)?;
        let sum = a.add(&b)?;
        sum.to_vec()?
    };
    device.close()?;
    runtime.close()?;

    let expected: Vec<f32> = lhs.iter().zip(rhs).map(|(a, b)| a + b).collect();
    if result != expected {
        return Err(format!("expected {expected:?}, got {result:?}").into());
    }
    println!("{lhs:?} + {rhs:?} = {result:?}");
    Ok(())
}
