//! Small CPU fixtures for the real QSA and DeltaNet blocks, without model files.
use super::*;

fn weights(rows: usize, cols: usize) -> Result<Tensor> {
    let data: Vec<_> = (0..rows * cols)
        .map(|i| ((7 * i % 13) as f32 - 6.0) / 16.0)
        .collect();
    Ok(Tensor::from_vec(data, (rows, cols), &Device::Cpu)?)
}

fn input(rows: &[[f32; 4]]) -> Result<Tensor> {
    let data: Vec<_> = rows.iter().flatten().copied().collect();
    Ok(Tensor::from_vec(data, (1, rows.len(), 4), &Device::Cpu)?)
}

fn assert_close(a: &Tensor, b: &Tensor) -> Result<()> {
    assert_eq!(a.dims(), b.dims());
    let xa = a.flatten_all()?.to_vec1::<f32>()?;
    let xb = b.flatten_all()?.to_vec1::<f32>()?;
    for (x, y) in xa.iter().zip(&xb) {
        assert!((x - y).abs() < 1e-5, "{x} vs {y}");
    }
    Ok(())
}

fn qsa() -> Result<QsaFullAttentionLayer> {
    let norm = Tensor::zeros(4, DType::F32, &Device::Cpu)?;
    Ok(QsaFullAttentionLayer {
        n_head: 1,
        n_kv_head: 1,
        head_dim: 4,
        rotary_dim: 2,
        eps: 1e-6,
        idx_n_heads: 1,
        idx_head_dim: 4,
        idx_budget: 2,
        idx_compress_ratio: 2,
        index_qk_proj: weights(8, 4)?,
        idx_q_norm: norm.clone(),
        idx_k_norm: norm.clone(),
        q_proj: weights(8, 4)?,
        k_proj: weights(4, 4)?,
        v_proj: weights(4, 4)?,
        o_proj: weights(4, 4)?,
        q_norm: norm.clone(),
        k_norm: norm,
        kv_cache: None,
        compressed_k_blocks: vec![],
        tail_keys: vec![],
        tail_cos: vec![],
        tail_sin: vec![],
        total_seen_tokens: 0,
        saved_t0: None,
    })
}

fn qsa_forward(layer: &mut QsaFullAttentionLayer, rows: &[[f32; 4]]) -> Result<Tensor> {
    let cos = vec![1.0_f32; rows.len() * 2];
    let sin = vec![0.0_f32; rows.len() * 2];
    let c = Tensor::from_slice(&cos, (rows.len(), 2), &Device::Cpu)?;
    let s = Tensor::from_slice(&sin, (rows.len(), 2), &Device::Cpu)?;
    let (out, evicted) =
        layer.forward(&input(rows)?, &c, &s, &cos, &sin, 0, 16, rows.len() == 2)?;
    assert_eq!(evicted, 0);
    Ok(out)
}

const A: [f32; 4] = [1.0, -2.0, 3.0, -4.0];
const B: [f32; 4] = [0.0, 2.0, 1.0, 2.0];
const C: [f32; 4] = [-2.0, 0.0, 2.0, 1.0];

#[test]
fn qsa_pair_rollback_restores_kv_compression_and_tail() -> Result<()> {
    for prefix in 0..5 {
        let mut serial = qsa()?;
        let mut paired = qsa()?;
        for _ in 0..prefix {
            qsa_forward(&mut serial, &[C])?;
            qsa_forward(&mut paired, &[C])?;
        }
        let first = qsa_forward(&mut serial, &[A])?;
        let both = qsa_forward(&mut paired, &[A, B])?;
        assert_close(&first, &both.narrow(1, 0, 1)?)?;
        paired.rollback_to_t0()?;
        assert_eq!(serial.kv_len(), paired.kv_len());
        assert_eq!(serial.total_seen_tokens, paired.total_seen_tokens);
        assert_eq!(serial.compressed_k_blocks, paired.compressed_k_blocks);
        assert_eq!(serial.tail_keys, paired.tail_keys);
        assert_eq!(serial.tail_cos, paired.tail_cos);
        assert_eq!(serial.tail_sin, paired.tail_sin);
        let (k, v) = serial.kv_cache.as_ref().unwrap();
        let (kp, vp) = paired.kv_cache.as_ref().unwrap();
        assert_close(k, kp)?;
        assert_close(v, vp)?;
        assert_close(
            &qsa_forward(&mut serial, &[C])?,
            &qsa_forward(&mut paired, &[C])?,
        )?;
        assert!(paired.rollback_to_t0().is_err());
    }
    Ok(())
}

fn delta() -> Result<GatedDeltaNetLayer> {
    Ok(GatedDeltaNetLayer {
        num_k_heads: 1,
        num_v_heads: 1,
        head_k_dim: 4,
        head_v_dim: 4,
        key_dim: 4,
        value_dim: 4,
        conv_dim: 12,
        conv_kernel: 3,
        eps: 1e-6,
        output_gate_sigmoid: true,
        in_proj_fused: weights(18, 4)?,
        out_proj: weights(4, 4)?,
        conv1d_w: vec![0.25; 36],
        dt_bias: vec![0.2],
        a_exp: vec![0.8],
        norm_w: vec![1.0; 4],
        conv_state: vec![0.2; 24],
        recurrent_state: vec![0.1; 16],
        saved_conv_t0: vec![0.0; 24],
        saved_recurrent_t0: vec![0.0; 16],
    })
}

#[test]
fn delta_pair_accept_and_replay_match_serial() -> Result<()> {
    for reject in [true, false] {
        let mut serial = delta()?;
        let mut paired = delta()?;
        let first = serial.forward(&input(&[A])?, false)?;
        let both = paired.forward(&input(&[A, B])?, true)?;
        assert_close(&first, &both.narrow(1, 0, 1)?)?;
        if reject {
            paired.rollback_to_t0();
        } else {
            assert_close(
                &serial.forward(&input(&[B])?, false)?,
                &both.narrow(1, 1, 1)?,
            )?;
        }
        assert_eq!(serial.conv_state, paired.conv_state);
        assert_eq!(serial.recurrent_state, paired.recurrent_state);
        assert_close(
            &serial.forward(&input(&[C])?, false)?,
            &paired.forward(&input(&[C])?, false)?,
        )?;
    }
    Ok(())
}
