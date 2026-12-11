use super::{PHASE_LIMIT, sin_cos};

// IEEE-754 reference bits from range reduction and Taylor series in Python
// Decimal. Rounding to binary64 agreed at 100 and 180 decimal digits.
const CASES: &[(u64, u64, u64)] = &[
  // Tiny inputs and the limit of the shortcut.
  (
    0x0000_0000_0000_0000,
    0x0000_0000_0000_0000,
    0x3ff0_0000_0000_0000,
  ),
  (
    0x0000_0000_0000_0001,
    0x0000_0000_0000_0001,
    0x3ff0_0000_0000_0000,
  ),
  (
    0x0010_0000_0000_0000,
    0x0010_0000_0000_0000,
    0x3ff0_0000_0000_0000,
  ),
  (
    0x3e40_0000_0000_0000,
    0x3e40_0000_0000_0000,
    0x3ff0_0000_0000_0000,
  ),
  (
    0x3e3f_ffff_ffff_ffff,
    0x3e3f_ffff_ffff_ffff,
    0x3ff0_0000_0000_0000,
  ),
  (
    0x3e40_0000_0000_0001,
    0x3e40_0000_0000_0001,
    0x3ff0_0000_0000_0000,
  ),
  // Either side of a quadrant boundary, including a large multiple.
  (
    0x3fe9_21fb_5444_2d18,
    0x3fe6_a09e_667f_3bcc,
    0x3fe6_a09e_667f_3bcd,
  ),
  (
    0x3fe9_21fb_5444_2d17,
    0x3fe6_a09e_667f_3bcc,
    0x3fe6_a09e_667f_3bcd,
  ),
  (
    0x3fe9_21fb_5444_2d19,
    0x3fe6_a09e_667f_3bcd,
    0x3fe6_a09e_667f_3bcc,
  ),
  (
    0x3ff9_21fb_5444_2d18,
    0x3ff0_0000_0000_0000,
    0x3c91_a626_3314_5c07,
  ),
  (
    0x3ff9_21fb_5444_2d17,
    0x3ff0_0000_0000_0000,
    0x3cb4_6989_8cc5_1702,
  ),
  (
    0x3ff9_21fb_5444_2d19,
    0x3ff0_0000_0000_0000,
    0xbca7_2cec_e675_d1fd,
  ),
  (
    0x4009_21fb_5444_2d18,
    0x3ca1_a626_3314_5c07,
    0xbff0_0000_0000_0000,
  ),
  (
    0x4009_21fb_5444_2d17,
    0x3cc4_6989_8cc5_1702,
    0xbff0_0000_0000_0000,
  ),
  (
    0x4009_21fb_5444_2d19,
    0xbcb7_2cec_e675_d1fd,
    0xbff0_0000_0000_0000,
  ),
  (
    0x4012_d97c_7f33_21d2,
    0xbff0_0000_0000_0000,
    0xbcaa_7939_4c9e_8a0a,
  ),
  (
    0x4012_d97c_7f33_21d1,
    0xbff0_0000_0000_0000,
    0xbcd3_4f27_2993_d141,
  ),
  (
    0x4012_d97c_7f33_21d3,
    0xbff0_0000_0000_0000,
    0x3cc9_61b1_acd8_5d7d,
  ),
  (
    0x412f_5637_6459_29e8,
    0x3ff0_0000_0000_0000,
    0x3dcf_7335_6ece_057f,
  ),
  (
    0x412f_5637_6459_29e7,
    0x3ff0_0000_0000_0000,
    0x3de7_dccd_5bb3_8160,
  ),
  (
    0x412f_5637_6459_29e9,
    0x3ff0_0000_0000_0000,
    0xbdd0_4665_4898_fd41,
  ),
  // Either side of the former 2^20 cutoff.
  (
    0x4130_0000_0000_0000,
    0x3fd5_26cc_b2fc_8656,
    0x3fee_33ad_a92f_e2ae,
  ),
  (
    0x412f_ffff_ffff_ffff,
    0x3fd5_26cc_b2de_52a8,
    0x3fee_33ad_a935_2c61,
  ),
  (
    0x412f_ffff_ffff_fffe,
    0x3fd5_26cc_b2c0_1efa,
    0x3fee_33ad_a93a_7614,
  ),
  (
    0x4130_0000_0000_0001,
    0x3fd5_26cc_b338_edb1,
    0x3fee_33ad_a925_4f48,
  ),
  // Daily harmonic 4 at 2100-01-01 00:33 UTC.
  (
    0x4132_3589_651d_73cf,
    0x3fe1_6dae_d76b_3527,
    0x3fea_d663_a8b1_99f0,
  ),
  // Harmonic 5 of a one-second period at 2100-01-01 00:10 UTC, whose quadrant needs more
  // than 32 bits in the fixed-point fallback.
  (
    0x423e_01f9_2227_eeb3,
    0x3ee7_93ba_800c_4822,
    0x3fef_ffff_fff7_507d,
  ),
  // Harmonic 20 of a millisecond period at the end of 2200.
  (
    0x430a_0906_87df_dc0d,
    0xbfaa_7685_cf98_8bc4,
    0x3fef_f50c_f83b_8262,
  ),
  // Close to a large multiple of pi/2.
  (
    0x432f_ffff_ffff_85e1,
    0xbf54_08e5_8192_7922,
    0xbfef_fffe_6e9b_cac6,
  ),
  // The rounded reciprocal initially selects the neighboring quadrant.
  (
    0x432f_ffff_ffff_fffd,
    0x3fe1_7a20_eef8_766a,
    0x3fea_ce4a_7a9d_8132,
  ),
  // The last inputs in the portable range.
  (
    0x432f_ffff_ffff_ffff,
    0x3fef_ffcc_fcea_f107,
    0xbf7c_91a4_321f_73c8,
  ),
  (
    0x4330_0000_0000_0000,
    0x3feb_f996_908b_b506,
    0xbfdf_1300_d681_503f,
  ),
  // Cases near a rounding midpoint from the CORE-MATH sincos test inputs.
  (
    0x3fd1_c63d_f63d_59d0,
    0x3fd1_8bf9_1b16_3125,
    0x3fee_c618_c4f4_4476,
  ),
  (
    0x4002_9b79_8b15_66fc,
    0x3fe7_4d54_f555_0e5f,
    0xbfe5_ee98_6197_08f4,
  ),
  (
    0x4002_e843_9fd9_22de,
    0x3fe6_76ab_966a_6188,
    0xbfe6_ca44_00be_d903,
  ),
  (
    0x3fe7_b20f_440e_661f,
    0x3fe5_96b4_6ab8_1f0b,
    0x3fe7_9ed9_ad5b_d481,
  ),
  (
    0x3fe9_acfe_b6b0_01bc,
    0x3fe7_0213_c4e8_4609,
    0x3fe6_3d7e_05d6_57b1,
  ),
  (
    0x4000_0502_3d32_fee5,
    0x3fed_109a_d145_c88f,
    0xbfda_c690_9aed_ad7b,
  ),
  (
    0x3f80_0a33_764a_0a83,
    0x3f80_0a28_b72d_9785,
    0x3fef_ffbf_ae5f_d5b9,
  ),
  // Ordinary angles spread across the reduction range.
  (
    0x412b_0580_f98a_7dbe,
    0x3fef_c1d6_8c32_588c,
    0x3fbf_7a2d_0501_3dcd,
  ),
  (
    0x4101_32d8_f91b_7584,
    0xbfbd_9a8e_04ce_cf53,
    0xbfef_c90a_b6a3_e7c8,
  ),
  (
    0x412e_97d5_2f73_d2ee,
    0xbfef_2696_813b_9ea2,
    0x3fcd_4b21_e526_1937,
  ),
  (
    0x410e_759f_f97b_7508,
    0xbfc2_064a_00e4_6d60,
    0x3fef_ae5f_3f99_d57c,
  ),
  (
    0x410e_36d2_e4da_4f9c,
    0x3fe7_e428_b2cf_6789,
    0x3fe5_49e7_a71d_6c75,
  ),
  (
    0x4123_eecf_8905_9360,
    0xbfe3_b726_46f6_8c2f,
    0xbfe9_3487_b9da_f100,
  ),
  (
    0x4129_630a_be4b_977f,
    0x3fe3_7e78_cb5c_700c,
    0xbfe9_6076_fc0e_1a89,
  ),
  (
    0x4114_b9ad_0f95_3a6e,
    0x3fec_3f67_9e0a_6ba5,
    0x3fde_1238_6b02_2139,
  ),
];

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn portable_results_match_high_precision_reference_bits() {
  for &(angle, sine, cosine) in CASES {
    let magnitude = f64::from_bits(angle);
    assert!(magnitude <= PHASE_LIMIT);

    for angle in [magnitude, -magnitude] {
      let (actual_sine, actual_cosine) = sin_cos(angle);
      let sign = angle.to_bits() & (1 << 63);

      assert_eq!(actual_sine.to_bits(), sine ^ sign, "sine at {angle:e}");
      assert_eq!(actual_cosine.to_bits(), cosine, "cosine at {angle:e}");
    }
  }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn angles_beyond_the_cutoff_use_platform_trigonometry() {
  let just_above = f64::from_bits(0x4330_0000_0000_0001);
  assert_eq!(just_above, PHASE_LIMIT.next_up());

  // Compare against the same high-precision reference while allowing platform rounding.
  let (sine, cosine) = sin_cos(just_above);
  assert!(sine.to_bits().abs_diff(0x3fb0_53c3_5068_e10d) <= 1);
  assert!(cosine.to_bits().abs_diff(0xbfef_ef52_6a39_c993) <= 1);

  for angle in [just_above, -just_above, f64::MAX] {
    assert_eq!(sin_cos(angle), (angle.sin(), angle.cos()));
  }
}
