// BSIM4 4.8.3 portions Copyright (c) 2025 University of California.
// Licensed under ECL-2.0. See THIRD_PARTY.txt for attribution and terms.
// Modified by Tokito for Rust, automatic differentiation and solver integration.
// Evaluation: node currents, node charges and noise sources as functions of the
// local node voltages (all derivatives come from the dual numbers).

fn cst(x: f64) -> D {
    D::c(x)
}

/// `exp` with the model's limiter: linear continuation above the threshold,
/// constant `MIN_EXP` below `-threshold`.
fn dexp(a: D) -> D {
    if a.v > EXP_THR {
        a.chain(MAX_EXP * (1.0 + a.v - EXP_THR), MAX_EXP)
    } else if a.v < -EXP_THR {
        cst(MIN_EXP)
    } else {
        a.exp()
    }
}

/// `exp` that saturates to constants on both sides (junction leakage terms).
fn dexp_sat(a: D) -> D {
    if a.v > EXP_THR {
        cst(MAX_EXP)
    } else if a.v < -EXP_THR {
        cst(MIN_EXP)
    } else {
        a.exp()
    }
}

/// Soft clamp used for factors of the form `1/(1+t)` (continued linearly below -0.9).
fn inv09(t: D) -> D {
    if t.v >= -0.9 {
        1.0 / (1.0 + t)
    } else {
        (17.0 + 20.0 * t) / (0.8 + t)
    }
}

/// `1+t` continued rationally below -0.5.
fn soft05(t: D) -> D {
    if t.v >= -0.5 {
        1.0 + t
    } else {
        (1.0 + 3.0 * t) / (3.0 + 8.0 * t)
    }
}

/// Dual number version of [`theta_f`].
fn theta_d(t0: D) -> D {
    if t0.v < EXP_THR {
        let t1 = t0.exp();
        let t2 = t1 - 1.0;
        let t3 = t2 * t2;
        let t4 = t3 + 2.0 * t1 * MIN_EXP;
        t1 / t4
    } else {
        cst(1.0 / (MAX_EXP - 2.0))
    }
}

fn bump(v: &mut [D], k: usize, x: D) {
    v[k] = v[k] + x;
}

/// Poly-gate depletion: effective gate voltage.
fn poly_depletion(phi: f64, ngate: f64, epsgate: f64, coxe: f64, vgs: D) -> D {
    if ngate > 1.0e18 && ngate < 1.0e25 && vgs.v > phi && epsgate != 0.0 {
        let t1 = 1.0e6 * CHARGE * epsgate * ngate / (coxe * coxe);
        let t8 = vgs - phi;
        let t4 = (1.0 + 2.0 * t8 / t1).sqrt();
        let t2 = 2.0 * t8 / (t4 + 1.0);
        let t3 = 0.5 * t2 * t2 / t1;
        let t7 = 1.12 - t3 - 0.05;
        let t6 = (t7 * t7 + 0.224).sqrt();
        let t5 = 1.12 - 0.5 * (t7 + t6);
        vgs - t5
    } else {
        vgs
    }
}

/// Smooth `Vdseff` of the C-V model.
fn vdseff_cv(vdsat: D, vds: D) -> D {
    let t0 = vdsat - vds - DELTA_4;
    let t1 = (t0 * t0 + 4.0 * DELTA_4 * vdsat).sqrt();
    let mut r = if t0.v >= 0.0 {
        vdsat - 0.5 * (t0 + t1)
    } else {
        let t3 = (DELTA_4 + DELTA_4) / (t1 - t0);
        vdsat * (1.0 - t3)
    };
    if vds.v == 0.0 {
        r.v = 0.0;
    }
    r
}

/// Junction diode current (including the minimum conductance) of one side.
struct Jn {
    sat: f64,
    nvtm: f64,
    bv: f64,
    xjbv: f64,
    xexpbv: f64,
    vjm_fwd: f64,
    ivj_fwd: f64,
    slp_fwd: f64,
    vjm_rev: f64,
    ivj_rev: f64,
    slp_rev: f64,
}

impl Jn {
    fn current(&self, vj: D, diomod: i64, gm: f64) -> D {
        if self.sat <= 0.0 {
            return vj * gm;
        }
        let sat = self.sat;
        match diomod {
            0 => {
                let e = (vj / self.nvtm).exp();
                let t1 = self.xjbv * (-(vj + self.bv) / self.nvtm).exp();
                sat * (e + self.xexpbv - t1 - 1.0) + vj * gm
            }
            1 => {
                let t2 = vj / self.nvtm;
                if t2.v < -EXP_THR {
                    vj * gm + sat * (MIN_EXP - 1.0)
                } else if vj.v <= self.vjm_fwd {
                    sat * (t2.exp() - 1.0) + vj * gm
                } else {
                    let t0 = self.ivj_fwd / self.nvtm;
                    (vj - self.vjm_fwd) * t0 + (self.ivj_fwd - sat) + vj * gm
                }
            }
            _ => {
                if vj.v < self.vjm_rev {
                    let t0 = vj / self.nvtm;
                    let e = if t0.v < -EXP_THR {
                        cst(MIN_EXP)
                    } else {
                        t0.exp()
                    };
                    let t1 = e - 1.0;
                    let t2 = (vj - self.vjm_rev) * self.slp_rev + self.ivj_rev;
                    t1 * t2 + vj * gm
                } else if vj.v <= self.vjm_fwd {
                    let t0 = vj / self.nvtm;
                    let e = if t0.v < -EXP_THR {
                        cst(MIN_EXP)
                    } else {
                        t0.exp()
                    };
                    let t1 = (vj + self.bv) / self.nvtm;
                    let t2 = if t1.v > EXP_THR {
                        cst(MIN_EXP)
                    } else {
                        (-t1).exp()
                    };
                    sat * (e + self.xexpbv - 1.0 - t2 * self.xjbv) + vj * gm
                } else {
                    (vj - self.vjm_fwd) * self.slp_fwd + self.ivj_fwd + vj * gm
                }
            }
        }
    }
}

/// Voltage dependent junction charge of a diffusion (area, sidewall, gate sidewall).
fn jct_charge(v: D, cz: &[f64; 3], phi: &[f64; 3], mj: &[f64; 3]) -> D {
    if v.v < 0.0 {
        let mut q = cst(0.0);
        for k in 0..3 {
            if cz[k] > 0.0 {
                let arg = 1.0 - v / phi[k];
                let sarg = if mj[k] == 0.5 {
                    1.0 / arg.sqrt()
                } else {
                    (arg.ln() * -mj[k]).exp()
                };
                q = q + (1.0 - arg * sarg) * (phi[k] * cz[k] / (1.0 - mj[k]));
            }
        }
        q
    } else {
        let t0 = cz[0] + cz[1] + cz[2];
        let t1 = v * (cz[0] * mj[0] / phi[0] + cz[1] * mj[1] / phi[1] + cz[2] * mj[2] / phi[2]);
        v * (t0 + 0.5 * t1)
    }
}

impl Bsim4 {
    fn jn_s(&self) -> Jn {
        Jn {
            sat: self.source_sat,
            nvtm: self.nvtms,
            bv: self.bvs,
            xjbv: self.xjbvs,
            xexpbv: self.xexpbvs,
            vjm_fwd: self.vjsm_fwd,
            ivj_fwd: self.ivjsm_fwd,
            slp_fwd: self.sslp_fwd,
            vjm_rev: self.vjsm_rev,
            ivj_rev: self.ivjsm_rev,
            slp_rev: self.sslp_rev,
        }
    }
    fn jn_d(&self) -> Jn {
        Jn {
            sat: self.drain_sat,
            nvtm: self.nvtmd,
            bv: self.bvd,
            xjbv: self.xjbvd,
            xexpbv: self.xexpbvd,
            vjm_fwd: self.vjdm_fwd,
            ivj_fwd: self.ivjdm_fwd,
            slp_fwd: self.dslp_fwd,
            vjm_rev: self.vjdm_rev,
            ivj_rev: self.ivjdm_rev,
            slp_rev: self.dslp_rev,
        }
    }

    /// Tunnelling assisted reverse junction current (a 3 term sum).
    fn tat(&self, vj: D, vts: [f64; 3], nj: [f64; 3], rev: &[f64; 3]) -> D {
        let mut s = cst(0.0);
        for k in 0..3 {
            let nvt = self.vtm0 * nj[k];
            let t0 = if vts[k] - vj.v < vts[k] * 1e-3 {
                -vj / nvt * 1.0e3
            } else {
                let t9 = 1.0 / (vts[k] - vj);
                -vj / nvt * vts[k] * t9
            };
            let t1 = dexp(t0);
            s = s + (t1 - 1.0) * rev[k];
        }
        s
    }

    pub(super) fn eval(
        &self,
        v: &[D],
        lam: f64,
        noise: bool,
        ac: bool,
        saved: Option<&mut super::MosPoint>,
    ) -> Out {
        self.eval_with_pair(v, lam, noise, ac, saved, None)
    }

    pub(super) fn eval_with_pair(
        &self,
        v: &[D],
        lam: f64,
        noise: bool,
        ac: bool,
        saved: Option<&mut super::MosPoint>,
        pair: Option<&mut Option<super::InducedGate>>,
    ) -> Out {
        let legacy = self.bsim3_noise.is_some();
        let n = v.len();
        let ty = self.ty;
        let p = &self.p;
        let z = cst(0.0);
        let vt = |k: usize| v[k];
        let (vdp, vsp, vgp, vbp) = (vt(self.n_dp), vt(self.n_sp), vt(self.n_gp), vt(self.n_bp));
        let (vgm_, vdb_, vsb_) = (vt(self.n_gm), vt(self.n_db), vt(self.n_sb));
        let rbody = self.rbodymod != 0;

        // junction and intrinsic voltages in the n-type frame
        let vds = (vdp - vsp) * ty;
        let vgs = (vgp - vsp) * ty;
        let vbs = (vbp - vsp) * ty;
        let vgms = (vgm_ - vsp) * ty;
        let vdbs = (vdb_ - vsp) * ty;
        let vsbs = (vsb_ - vsp) * ty;
        let vbd = vbs - vds;
        let vgd = vgs - vds;
        let vgb = vgs - vbs;
        let vgmd = vgms - vds;
        let vgmb = vgms - vbs;
        let vdbd = vdbs - vds;
        let (vbs_jct, vbd_jct) = if rbody { (vsbs, vdbd) } else { (vbs, vbd) };

        // ---- junction currents
        let mut cbs = self.jn_s().current(vbs_jct, self.diomod, self.gmin);
        let mut cbd = self.jn_d().current(vbd_jct, self.diomod, self.gmin);
        cbs = cbs
            - self.tat(
                vbs_jct,
                [self.vtss, self.vtssws, self.vtsswgs],
                [self.njts_t[0], self.njts_t[1], self.njts_t[2]],
                &self.s_rev,
            );
        cbd = cbd
            - self.tat(
                vbd_jct,
                [self.vtsd, self.vtsswd, self.vtsswgd],
                [self.njts_t[3], self.njts_t[4], self.njts_t[5]],
                &self.d_rev,
            );

        // ---- operating mode
        let fwd = vds.v >= 0.0;
        let (vds_a, vgs_a, vbs_a) = if fwd {
            (vds, vgs, vbs)
        } else {
            (-vds, vgd, vbd)
        };

        let nf = self.nf;
        let toxe = self.toxe;
        let coxe = self.coxe;
        let epssub = self.epssub;
        let vtm = self.vtm;
        let vtm0 = self.vtm0;
        let leff = p.leff;

        // ---- body effect and threshold voltage
        let t0 = vbs_a - self.vbsc - 0.001;
        let t1 = (t0 * t0 - 0.004 * self.vbsc).sqrt();
        let mut vbseff = if t0.v >= 0.0 {
            self.vbsc + 0.5 * (t0 + t1)
        } else {
            let t2 = -0.002 / (t1 - t0);
            self.vbsc * (1.0 + t2)
        };
        let t9 = 0.95 * p.phi;
        let t0 = t9 - vbseff - 0.001;
        let t1 = (t0 * t0 + 0.004 * t9).sqrt();
        if legacy {
            if vbseff.v < vbs_a.v {
                vbseff.v = vbs_a.v;
            }
        } else {
            vbseff = t9 - 0.5 * (t0 + t1);
        }
        let phis = p.phi - vbseff;
        let sqrt_phis = phis.sqrt();
        let (phis, sqrt_phis) = if legacy && vbseff.v > 0.0 {
            (
                p.phi * p.phi / (p.phi + vbseff),
                p.phi * p.sqrtphi / (p.phi + 0.5 * vbseff),
            )
        } else {
            (phis, sqrt_phis)
        };
        let theta_d = |x: D| {
            if legacy {
                let a = if x.v > 2.0 * EXP_THR {
                    cst(MIN_EXP)
                } else {
                    (-0.5 * x).exp()
                };
                a * (1.0 + 2.0 * a)
            } else {
                theta_d(x)
            }
        };
        let xdep = p.xdep0 * sqrt_phis / p.sqrtphi;
        let v0 = p.vbi - p.phi;
        let t3 = xdep.sqrt();
        let t0 = p.dvt2 * vbseff;
        let t1 = soft05(t0);
        let lt1 = self.factor1 * t3 * t1;
        let t0 = p.dvt2w * vbseff;
        let t1 = soft05(t0);
        let ltw = self.factor1 * t3 * t1;
        let theta0 = theta_d(p.dvt1 * leff / lt1);
        let delt_vth = theta0 * (p.dvt0 * v0);
        let t5 = theta_d(p.dvt1w * p.weff * leff / ltw);
        let t2 = t5 * (p.dvt0w * v0);
        let temp_ratio = self.temp / self.tnom - 1.0;
        let t0 = (1.0 + p.lpe0 / leff).sqrt();
        let t1 =
            p.k1ox * (t0 - 1.0) * p.sqrtphi + (p.kt1 + p.kt1l / leff + vbseff * p.kt2) * temp_ratio;
        let vth_narrow_w = toxe * p.phi / (p.weff + p.w0);
        let mut t3 = self.eta0 + vbseff * p.etab;
        if t3.v < 1.0e-4 {
            let t9 = 1.0 / (3.0 - 2.0e4 * t3);
            t3 = (2.0e-4 - t3) * t9;
        }
        let dibl_sft = t3 * p.theta0vb0 * vds_a;
        let lpe_vb = (1.0 + p.lpeb / leff).sqrt();
        let mut vth = ty * self.vth0 + (p.k1ox * sqrt_phis - p.k1 * p.sqrtphi) * lpe_vb
            - self.k2ox * vbseff
            - delt_vth
            - t2
            + (p.k3 + p.k3b * vbseff) * vth_narrow_w
            + t1
            - dibl_sft;
        let tmp1 = epssub / xdep;
        let nstar = vtm / Q_CH * (coxe + tmp1.v + p.cit);
        let tmp2 = tmp1 * p.nfactor;
        let tmp3 = vbseff * p.cdscb + vds_a * p.cdscd + p.cdsc;
        let tmp4 = (tmp2 + tmp3 * theta0 + p.cit) / coxe;
        let nn = if tmp4.v >= -0.5 {
            1.0 + tmp4
        } else {
            (1.0 + 3.0 * tmp4) / (3.0 + 8.0 * tmp4)
        };
        if p.dvtp0 > 0.0 {
            let t0 = -p.dvtp1 * vds_a;
            let t2 = if t0.v < -EXP_THR {
                cst(MIN_EXP)
            } else {
                t0.exp()
            };
            let t3 = p.dvtp0 * (1.0 + t2) + leff;
            let vt_ = if self.tempmod < 2 { vtm } else { vtm0 };
            let t4 = (leff / t3).ln() * vt_;
            vth = vth - nn * t4;
        }
        if !(p.dvtp4 == 0.0 || p.dvtp2factor == 0.0) {
            let t1 = vds_a * (2.0 * p.dvtp4);
            let t0 = dexp(t1);
            let dits_sft2 = (t0 - 1.0) / (t0 + 1.0) * p.dvtp2factor;
            vth = vth - dits_sft2;
        }
        let von = vth;

        // ---- effective gate voltage (poly depletion)
        let t0 = self.vfb + p.phi;
        let vgs_eff_s = poly_depletion(t0, p.ngate, EPSSI, coxe, vgs);
        let vgd_eff_s = poly_depletion(t0, p.ngate, EPSSI, coxe, vgd);
        let vgs_eff = if fwd { vgs_eff_s } else { vgd_eff_s };
        let vgst = vgs_eff - vth;
        let t0 = nn * vtm;
        let t1 = vgst * p.mstar;
        let t2 = t1 / t0;
        let t10 = if t2.v > EXP_THR {
            t1
        } else if t2.v < -EXP_THR {
            nn * (vtm * (1.0 + MIN_EXP).ln())
        } else {
            nn * (vtm * (1.0 + t2.exp()).ln())
        };
        let t1 = p.voffcbn - (1.0 - p.mstar) * vgst;
        let t2 = t1 / t0;
        let t9 = if t2.v < -EXP_THR {
            p.mstar + nn * (coxe * MIN_EXP / p.cdep0)
        } else if t2.v > EXP_THR {
            p.mstar + nn * (coxe * MAX_EXP / p.cdep0)
        } else {
            let t4 = t2.exp() * (coxe / p.cdep0);
            p.mstar + nn * t4
        };
        let vgsteff = t10 / t9;

        // ---- effective width, source/drain resistance factor
        let t9 = sqrt_phis - p.sqrtphi;
        let mut weff = p.weff - 2.0 * (p.dwg * vgsteff + p.dwb * t9);
        if weff.v < 2.0e-8 {
            let t0 = 1.0 / (6.0e-8 - 2.0 * weff);
            weff = 2.0e-8 * (4.0e-8 - weff) * t0;
        }
        let rds = if legacy {
            p.rds0 / inv09(p.prwg * vgsteff + p.prwb * t9)
        } else if self.rdsmod == 1 {
            z
        } else {
            let t0 = 1.0 + p.prwg * vgsteff;
            let t1 = p.prwb * t9;
            let t2 = 1.0 / t0 + t1;
            let t3 = t2 + (t2 * t2 + 0.01).sqrt();
            let t4 = p.rds0 * 0.5;
            t3 * t4 + p.rdswmin
        };

        // ---- bulk charge factor
        let t9 = 0.5 * p.k1ox * lpe_vb / sqrt_phis;
        let t1 = if legacy {
            t9
        } else {
            t9 + self.k2ox - p.k3b * vth_narrow_w
        };
        let t9 = (xdep * p.xj).sqrt();
        let tmp1 = t9 * 2.0 + leff;
        let t5 = leff / tmp1;
        let tmp2 = t5 * p.a0;
        let tmp3 = p.weff + p.b1;
        let tmp4 = p.b0 / tmp3;
        let t2 = tmp2 + tmp4;
        let t6 = t5 * t5;
        let t7 = t5 * t6;
        let abulk0_raw = 1.0 + t1 * t2;
        let t8 = p.ags * p.a0 * t7;
        let abulk_raw = abulk0_raw - t1 * t8 * vgsteff;
        let mut abulk0 = abulk0_raw;
        if abulk0.v < 0.1 {
            let t9 = 1.0 / (3.0 - 20.0 * abulk0);
            abulk0 = (0.2 - abulk0) * t9;
        }
        let mut abulk = abulk_raw;
        if abulk.v < 0.1 {
            let t9 = 1.0 / (3.0 - 20.0 * abulk);
            abulk = (0.2 - abulk) * t9;
        }
        let abulk_stored = abulk;
        let t0 = inv09(vbseff * p.keta);
        let abulk0_pre = abulk0;
        abulk = abulk * t0;
        abulk0 = abulk0_pre * t0;
        let _ = abulk0;
        let abulk0_q = abulk0_pre * inv09(vbseff * p.ketac);

        // ---- mobility
        let t14 = 0.0;
        let t5m = match self.mobmod {
            0 => {
                let t0 = vgsteff + vth + vth - t14;
                let t2 = p.ua + p.uc * vbseff;
                let t3 = t0 / toxe;
                let t12 = (vth * vth + 0.0001).sqrt();
                let t9 = 1.0 / (vgsteff + 2.0 * t12);
                let t10 = t9 * toxe;
                let t8 = t10 * t10 * vth * p.ud;
                let t6 = t8 * vth;
                t3 * (t2 + p.ub * t3) + t6
            }
            1 => {
                let t0 = vgsteff + vth + vth - t14;
                let t2 = 1.0 + p.uc * vbseff;
                let t3 = t0 / toxe;
                let t4 = t3 * (p.ua + p.ub * t3);
                let t12 = (vth * vth + 0.0001).sqrt();
                let t9 = 1.0 / (vgsteff + 2.0 * t12);
                let t10 = t9 * toxe;
                let t8 = t10 * t10 * vth * p.ud;
                let t6 = t8 * vth;
                t4 * t2 + t6
            }
            2 if legacy => {
                let field = vgsteff / toxe;
                field * (p.ua + p.uc * vbseff + p.ub * field)
            }
            2 | 6 => {
                let t0 = (vgsteff + self.vtfbphi1) / toxe;
                let t1 = (t0.ln() * p.eu).exp();
                let t2 = p.ua + p.uc * vbseff;
                if self.mobmod == 2 {
                    let t12 = (vth * vth + 0.0001).sqrt();
                    let t9 = 1.0 / (vgsteff + 2.0 * t12);
                    let t10 = t9 * toxe;
                    let t8 = t10 * t10 * vth * p.ud;
                    let t6 = t8 * vth;
                    t1 * t2 + t6
                } else {
                    let t12 = (self.vtfbphi1 * self.vtfbphi1 + 0.0001).sqrt();
                    let t9 = 1.0 / (vgsteff + 2.0 * t12);
                    let t10 = t9 * toxe;
                    let t8 = t10 * t10 * (p.ud * self.vtfbphi1);
                    let t6 = t8 * self.vtfbphi1;
                    t1 * t2 + t6
                }
            }
            4 => {
                let t0 = vgsteff + self.vtfbphi1 - t14;
                let t2 = p.ua + p.uc * vbseff;
                let t3 = t0 / toxe;
                let t12 = (self.vtfbphi1 * self.vtfbphi1 + 0.0001).sqrt();
                let t9 = 1.0 / (vgsteff + 2.0 * t12);
                let t10 = t9 * toxe;
                let t8 = t10 * t10 * (p.ud * self.vtfbphi1);
                let t6 = t8 * self.vtfbphi1;
                t3 * (t2 + p.ub * t3) + t6
            }
            5 => {
                let t0 = vgsteff + self.vtfbphi1 - t14;
                let t2 = 1.0 + p.uc * vbseff;
                let t3 = t0 / toxe;
                let t4 = t3 * (p.ua + p.ub * t3);
                let t12 = (self.vtfbphi1 * self.vtfbphi1 + 0.0001).sqrt();
                let t9 = 1.0 / (vgsteff + 2.0 * t12);
                let t10 = t9 * toxe;
                let t8 = t10 * t10 * (p.ud * self.vtfbphi1);
                let t6 = t8 * self.vtfbphi1;
                t4 * t2 + t6
            }
            _ => {
                let t0 = (vgsteff + self.vtfbphi1) * (1.0e-8 / toxe / 6.0);
                let t1 = (t0.ln() * p.eu).exp();
                let t2 = p.ua + p.uc * vbseff;
                let t10 = ((0.5 + 0.5 * vgsteff / p.vgsteffvth).ln() * p.ucs).exp();
                let t11 = p.ud / t10;
                t1 * t2 + t11
            }
        };
        let denomi = if t5m.v >= -0.8 {
            1.0 + t5m
        } else {
            let t9 = 1.0 / (7.0 + 10.0 * t5m);
            (0.6 + t5m) * t9
        };
        let ueff = self.u0temp / denomi;
        let wvcox = weff * (self.vsattemp * coxe);
        let wvcox_rds = wvcox * rds;
        let esat = 2.0 * self.vsattemp / ueff;
        let mut esat_l = esat * leff;
        let lambda = if p.a1 == 0.0 {
            cst(p.a2)
        } else if p.a1 > 0.0 {
            let t0 = 1.0 - p.a2;
            let t1 = t0 - p.a1 * vgsteff - 0.0001;
            let t2 = (t1 * t1 + 0.0004 * t0).sqrt();
            p.a2 + t0 - 0.5 * (t1 + t2)
        } else {
            let t1 = p.a2 + p.a1 * vgsteff - 0.0001;
            let t2 = (t1 * t1 + 0.0004 * p.a2).sqrt();
            0.5 * (t1 + t2)
        };
        let vgst2vtm = vgsteff + 2.0 * vtm;
        let vdsat = if rds.v == 0.0 && lambda.v == 1.0 {
            let t0 = 1.0 / (abulk * esat_l + vgst2vtm);
            esat_l * vgst2vtm * t0
        } else {
            let t9 = abulk * wvcox_rds;
            let t7 = vgst2vtm * t9;
            let t6 = vgst2vtm * wvcox_rds;
            let t0 = 2.0 * abulk * (t9 - 1.0 + 1.0 / lambda);
            let t1 = vgst2vtm * (2.0 / lambda - 1.0) + abulk * esat_l + 3.0 * t7;
            let t2 = vgst2vtm * (esat_l + 2.0 * t6);
            let t3 = (t1 * t1 - 2.0 * t0 * t2).sqrt();
            (t1 - t3) / t0
        };
        let t1 = vdsat - vds_a - p.delta;
        let t2 = (t1 * t1 + 4.0 * p.delta * vdsat).sqrt();
        let mut vdseff = if t1.v >= 0.0 {
            vdsat - 0.5 * (t1 + t2)
        } else {
            let t4 = 2.0 * p.delta / (t2 - t1);
            vdsat * (1.0 - t4)
        };
        if vds_a.v == 0.0 {
            vdseff.v = 0.0;
        }
        if vdseff.v > vds_a.v {
            vdseff = vds_a;
        }
        let diff_vds = vds_a - vdseff;
        if self.lambda_given {
            let t1 = ueff * leff;
            let t2 = p.lambda / t1;
            let t5 = 1.0 / (esat * p.litl);
            let t6 = 1.0 + diff_vds * t5;
            let t7 = 2.0 / (t6 * t6 + 1.0);
            let t8 = 1.0 - t7;
            let t10 = 1.0 + t2 * t8;
            esat_l = esat_l * t10;
        }
        let esat = esat_l / leff;
        let tmp4 = 1.0 - 0.5 * abulk * vdsat / vgst2vtm;
        let t9 = wvcox_rds * vgsteff;
        let t0 = esat_l + vdsat + 2.0 * t9 * tmp4;
        let t9 = wvcox_rds * abulk;
        let t1 = 2.0 / lambda - 1.0 + t9;
        let vasat = t0 / t1;
        let tmp2 = 2.0e8 * self.toxp;
        let t0 = (vgsteff + self.vtfbphi2) / tmp2;
        let tmp3 = (t0.ln() * (self.bdos * 0.7)).exp();
        let t1 = 1.0 + tmp3;
        let tcen = self.ados * 1.9e-9 / t1;
        let coxeff = epssub * self.coxp / (tcen * self.coxp + epssub);
        let coxeff = if legacy { cst(coxe) } else { coxeff };
        let coxeff_wovl = coxeff * weff / leff;
        let beta = ueff * coxeff_wovl;
        let abov_vgst2vtm = abulk / vgst2vtm;
        let t0 = 1.0 - 0.5 * vdseff * abov_vgst2vtm;
        let fgche1 = vgsteff * t0;
        let t9 = vdseff / esat_l;
        let fgche2 = 1.0 + t9;
        let gche = beta * fgche1 / fgche2;
        let t0 = 1.0 + gche * rds;
        let idl = gche / t0;
        let fp = if p.fprout <= 0.0 {
            cst(1.0)
        } else {
            let t9 = p.fprout * leff.sqrt() / vgst2vtm;
            1.0 / (1.0 + t9)
        };
        let t8 = p.pvag / esat_l;
        let t9 = t8 * vgsteff;
        let pvag_term = if t9.v > -0.9 {
            1.0 + t9
        } else {
            let t4 = 1.0 / (17.0 + 20.0 * t9);
            (0.8 + t9) * t4
        };
        let (vaclm, cclm) = if p.pclm > MIN_EXP && diff_vds.v > 1.0e-10 {
            let t0 = 1.0 + rds * idl;
            let t2 = vdsat / esat;
            let t1 = t2 + leff;
            let cclm = fp * pvag_term * t0 * t1 / (p.pclm * p.litl);
            (cclm * diff_vds, cclm)
        } else {
            (cst(MAX_EXP), cst(MAX_EXP))
        };
        let vadibl = if p.thetarout > MIN_EXP {
            let t8 = abulk * vdsat;
            let t0 = vgst2vtm * t8;
            let t1 = vgst2vtm + t8;
            let mut va = (vgst2vtm - t0 / t1) / p.thetarout;
            let t7 = vbseff * p.pdiblb;
            va = va * inv09(t7);
            va * pvag_term
        } else {
            cst(MAX_EXP)
        };
        let va = vasat + vaclm;
        let t0 = vds_a * p.pditsd;
        let t1 = if t0.v > EXP_THR {
            cst(MAX_EXP)
        } else {
            t0.exp()
        };
        let vadits = if p.pdits > MIN_EXP {
            let t2 = 1.0 + self.pditsl * leff;
            (1.0 + t2 * t1) / p.pdits * fp
        } else {
            cst(MAX_EXP)
        };
        let vascbe = if p.pscbe2 > 0.0 && p.pscbe1 >= 0.0 {
            if diff_vds.v > p.pscbe1 * p.litl / EXP_THR {
                let t0 = p.pscbe1 * p.litl / diff_vds;
                t0.exp() * (leff / p.pscbe2)
            } else {
                cst(MAX_EXP * leff / p.pscbe2)
            }
        } else {
            cst(MAX_EXP)
        };
        let t9 = diff_vds / vadibl;
        let mut idsa = idl * (1.0 + t9);
        let t9 = diff_vds / vadits;
        idsa = idsa * (1.0 + t9);
        let t0 = (va / vasat).ln();
        let t1 = t0 / cclm;
        idsa = idsa * (1.0 + t1);
        if legacy {
            // BSIM3 combines channel length modulation and DIBL in parallel.
            let clm = if diff_vds.v > 1e-10 && p.pclm > 0.0 {
                diff_vds * leff * (1.0 + vgsteff / (abulk * esat_l)) / (p.pclm * p.litl)
            } else {
                cst(MAX_EXP)
            };
            let early = vasat + 1.0 / (1.0 / (clm * pvag_term) + 1.0 / vadibl);
            idsa = idl * (1.0 + diff_vds / early);
        }
        // substrate current (impact ionisation)
        let tmp = p.alpha0 + p.alpha1 * leff;
        let isub = if tmp <= 0.0 || p.beta0 <= 0.0 {
            z
        } else {
            let t2 = tmp / leff;
            let t1 = if diff_vds.v > p.beta0 / EXP_THR {
                let t0 = -p.beta0 / diff_vds;
                diff_vds * t2 * t0.exp()
            } else {
                diff_vds * (t2 * MIN_EXP)
            };
            t1 * (idsa * vdseff)
        };
        let t9 = diff_vds / vascbe;
        let ids = idsa * (1.0 + t9);
        let mut cdrain = ids * vdseff;
        if self.vtl_given {
            let t12 = 1.0 / leff / coxeff_wovl;
            let t11 = t12 / vgsteff;
            let vs = cdrain * t11;
            let t0 = 6.0;
            let t1 = vs / (p.vtl * p.tfactor);
            let fsevl = if t1.v > 0.0 {
                let t2 = 1.0 + (t1.ln() * t0).exp();
                1.0 / (t2.ln() / t0).exp()
            } else {
                cst(1.0)
            };
            cdrain = cdrain * fsevl;
        }
        let idov_vds = ids.v.max(self.idovvdsc);

        // gate resistance (rgateMod 2/3): bias dependent conductance
        let mut gcrg = z;
        if self.rgatemod > 1 || self.relaxation.is_some() || self.deficit.is_some() {
            let t9 = p.xrcrg2 * vtm;
            let t0 = beta * t9;
            gcrg = (t0 + ids) * p.xrcrg1;
            if nf != 1.0 {
                gcrg = gcrg * nf;
            }
            if self.rgatemod == 2 {
                let geltd = self.grgeltd;
                gcrg = gcrg * geltd / (gcrg + geltd);
            }
        }

        // ---- source/drain series resistance (rdsMod = 1)
        let (mut gstot, mut gdtot) = (z, z);
        if self.rdsmod != 0 {
            let t0 = vgs - p.vfbsd;
            let t1 = (t0 * t0 + 1.0e-4).sqrt();
            let vgs_e = (t0 + t1) * 0.5;
            let t0 = 1.0 + p.prwg * vgs_e;
            let t1 = -(vbs * p.prwb);
            let t2 = 1.0 / t0 + t1;
            let t3 = t2 + (t2 * t2 + 0.01).sqrt();
            let rs = t3 * (p.rs0 * 0.5) + p.rswmin;
            gstot = self.gspr / (1.0 + rs * self.gspr);
            let t0 = vgd - p.vfbsd;
            let t1 = (t0 * t0 + 1.0e-4).sqrt();
            let vgd_e = (t0 + t1) * 0.5;
            let t0 = 1.0 + p.prwg * vgd_e;
            let t1 = -(vbd * p.prwb);
            let t2 = 1.0 / t0 + t1;
            let t3 = t2 + (t2 * t2 + 0.01).sqrt();
            let rd = t3 * (p.rd0 * 0.5) + p.rdwmin;
            gdtot = self.gdpr / (1.0 + rd * self.gdpr);
        }

        // ---- GIDL / GISL
        let t0 = 3.0 * toxe;
        let mut igidl = z;
        let mut igisl = z;
        if self.gidlmod == 0 {
            let t1 = (vds - vgs_eff_s - p.egidl) / t0;
            if !(p.agidl <= 0.0 || p.bgidl <= 0.0 || t1.v <= 0.0 || p.cgidl <= 0.0 || vbd.v > 0.0) {
                let t2 = p.bgidl / t1;
                let mut ig = if t2.v < 100.0 {
                    t1 * (p.agidl * p.weffcj) * (-t2).exp()
                } else {
                    t1 * (p.agidl * p.weffcj * 3.720075976e-44)
                };
                let t4 = vbd * vbd;
                let t5 = -vbd * t4;
                let t6 = t5 + p.cgidl;
                ig = ig * (t5 / t6);
                igidl = ig;
            }
            let t1 = (-vds - vgd_eff_s - p.egisl) / t0;
            if !(p.agisl <= 0.0 || p.bgisl <= 0.0 || t1.v <= 0.0 || p.cgisl <= 0.0 || vbs.v > 0.0) {
                let t2 = p.bgisl / t1;
                let mut ig = if t2.v < 100.0 {
                    t1 * (p.agisl * p.weffcj) * (-t2).exp()
                } else {
                    t1 * (p.agisl * p.weffcj * 3.720075976e-44)
                };
                let t4 = vbs * vbs;
                let t5 = -vbs * t4;
                let t6 = t5 + p.cgisl;
                ig = ig * (t5 / t6);
                igisl = ig;
            }
        } else {
            let t1 = (-vds - p.rgisl * vgd_eff_s - p.egisl) / t0;
            if !(p.agisl <= 0.0 || p.bgisl <= 0.0 || t1.v <= 0.0 || p.cgisl < 0.0) {
                let t2 = p.bgisl / t1;
                let mut ig = if t2.v < EXPL_THR {
                    t1 * (p.weffcj * p.agisl) * (-t2).exp()
                } else {
                    t1 * (p.weffcj * p.agisl * MIN_EXPL)
                };
                let mut t4 = vbs - p.fgisl;
                if t4.v > self.gidlclamp {
                    t4 = cst(self.gidlclamp);
                }
                let t6 = if t4.v == 0.0 {
                    cst(MAX_EXPL)
                } else {
                    let t5 = p.kgisl / t4;
                    if t5.v < EXPL_THR {
                        t5.exp()
                    } else {
                        cst(MAX_EXPL)
                    }
                };
                ig = ig * t6;
                igisl = ig;
            }
            let t1 = (vds - p.rgidl * vgs_eff_s - p.egidl) / t0;
            if !(p.agidl <= 0.0 || p.bgidl <= 0.0 || t1.v <= 0.0 || p.cgidl < 0.0) {
                let t2 = p.bgidl / t1;
                let mut ig = if t2.v < EXPL_THR {
                    t1 * (p.weffcj * p.agidl) * (-t2).exp()
                } else {
                    t1 * (p.weffcj * p.agidl * MIN_EXPL)
                };
                let mut t4 = vbd - p.fgidl;
                if t4.v > self.gidlclamp {
                    t4 = cst(self.gidlclamp);
                }
                let t6 = if t4.v == 0.0 {
                    cst(MAX_EXPL)
                } else {
                    let t5 = p.kgidl / t4;
                    if t5.v < EXPL_THR {
                        t5.exp()
                    } else {
                        cst(MAX_EXPL)
                    }
                };
                ig = ig * t6;
                igidl = ig;
            }
        }

        // ---- gate tunnelling currents
        let (mut igcs, mut igcd, mut igs, mut igd, mut igb) = (z, z, z, z, z);
        let tmpv = if self.tempmod < 2 { vtm } else { vtm0 };
        let mut voxacc = z;
        let mut voxdepinv = z;
        if self.igcmod != 0 || self.igbmod != 0 {
            let vfb = self.vfbzb;
            let v3 = vfb - vgs_eff + vbseff - DELTA_3;
            let t0 = if vfb <= 0.0 {
                (v3 * v3 - 4.0 * DELTA_3 * vfb).sqrt()
            } else {
                (v3 * v3 + 4.0 * DELTA_3 * vfb).sqrt()
            };
            let vfbeff = vfb - 0.5 * (v3 + t0);
            voxacc = vfb - vfbeff;
            if voxacc.v < 0.0 {
                voxacc = z;
            }
            let t0 = 0.5 * p.k1ox;
            let t3 = vgs_eff - vfbeff - vbseff - vgsteff;
            voxdepinv = if p.k1ox == 0.0 {
                z
            } else if t3.v < 0.0 {
                -t3
            } else {
                let t1 = (t3 + t0 * t0).sqrt();
                (t1 - t0) * p.k1ox
            };
            voxdepinv = voxdepinv + vgsteff;
        }
        let exp_sat = |t5: D| -> D { dexp_sat(t5) };
        if self.igcmod != 0 {
            let t0 = tmpv * p.nigc;
            let vx = if self.igcmod == 1 {
                vgs_eff - ty * self.vth0
            } else {
                vgs_eff - von
            };
            let vxnvt = vx / t0;
            let vaux = if vxnvt.v > EXP_THR {
                vx
            } else if vxnvt.v < -EXP_THR {
                cst(t0 * (1.0 + MIN_EXP).ln())
            } else {
                (1.0 + vxnvt.exp()).ln() * t0
            };
            let t2 = vgs_a * vaux;
            let t11 = p.aechvb;
            let t12 = p.bechvb;
            let t3 = p.aigc * p.cigc - p.bigc;
            let t4 = p.bigc * p.cigc;
            let t5 = (voxdepinv * t3 - t4 * voxdepinv * voxdepinv + p.aigc) * t12;
            let t6 = exp_sat(t5);
            let igc = t2 * t6 * t11;
            let pigcd = if self.pigcd_given {
                cst(p.pigcd)
            } else {
                let t11 = -p.bechvb;
                let t12 = vgsteff + 1.0e-20;
                let t13 = t11 / t12 / t12;
                (1.0 - 0.5 * vdseff / t12) * t13
            };
            let t7 = -pigcd * vdseff;
            let t8 = t7 * t7 + 2.0e-4;
            let t9 = exp_sat(t7);
            let t1 = t9 - 1.0 + 1.0e-4;
            let t10 = (t1 - t7) / t8;
            igcs = igc * t10;
            let t1 = t9 - 1.0 - 1.0e-4;
            let t10 = (t7 * t9 - t1) / t8;
            igcd = igc * t10;
            // gate to source/drain edge tunnelling
            let t0 = vgs - (p.vfbsd + p.vfbsdoff);
            let vgs_e = (t0 * t0 + 1.0e-4).sqrt();
            let t2 = vgs * vgs_e;
            let t11 = p.aechvbedges;
            let t12 = p.bechvbedge;
            let t3 = p.aigs * p.cigs - p.bigs;
            let t4 = p.bigs * p.cigs;
            let t5 = (vgs_e * t3 - t4 * vgs_e * vgs_e + p.aigs) * t12;
            igs = t2 * exp_sat(t5) * t11;
            let t0 = vgd - (p.vfbsd + p.vfbsdoff);
            let vgd_e = (t0 * t0 + 1.0e-4).sqrt();
            let t2 = vgd * vgd_e;
            let t11 = p.aechvbedged;
            let t3 = p.aigd * p.cigd - p.bigd;
            let t4 = p.bigd * p.cigd;
            let t5 = (vgd_e * t3 - t4 * vgd_e * vgd_e + p.aigd) * t12;
            igd = t2 * exp_sat(t5) * t11;
        }
        if self.igbmod != 0 {
            let vfb = self.vfbzb;
            // ngspice takes this drop at the body voltage, with the slope of the
            // limited one.
            let mut body = vbseff;
            body.v = vbs_a.v;
            let t0 = tmpv * p.nigbacc;
            let t1 = -vgs_eff + vbseff + vfb;
            let vxnvt = t1 / t0;
            let vaux = if vxnvt.v > EXP_THR {
                t1
            } else if vxnvt.v < -EXP_THR {
                cst(t0 * (1.0 + MIN_EXP).ln())
            } else {
                (1.0 + vxnvt.exp()).ln() * t0
            };
            let t2 = (vgs_a - body) * vaux;
            let mut t11 = 4.97232e-7 * p.weff * p.leff * p.toxratio;
            let mut t12 = -7.45669e11 * toxe;
            let t3 = p.aigbacc * p.cigbacc - p.bigbacc;
            let t4 = p.bigbacc * p.cigbacc;
            let t5 = (voxacc * t3 - t4 * voxacc * voxacc + p.aigbacc) * t12;
            let igbacc = t2 * exp_sat(t5) * t11;
            let t0 = tmpv * p.nigbinv;
            let t1 = voxdepinv - p.eigbinv;
            let vxnvt = t1 / t0;
            let vaux = if vxnvt.v > EXP_THR {
                t1
            } else if vxnvt.v < -EXP_THR {
                cst(t0 * (1.0 + MIN_EXP).ln())
            } else {
                (1.0 + vxnvt.exp()).ln() * t0
            };
            let t2 = (vgs_a - body) * vaux;
            t11 *= 0.75610;
            t12 *= 1.31724;
            let t3 = p.aigbinv * p.cigbinv - p.bigbinv;
            let t4 = p.bigbinv * p.cigbinv;
            let t5 = (voxdepinv * t3 - t4 * voxdepinv * voxdepinv + p.aigbinv) * t12;
            let igbinv = t2 * exp_sat(t5) * t11;
            igb = igbinv + igbacc;
        }
        // finger multiplicity
        let (cd, csub) = (cdrain * nf, isub * nf);
        let (igidl, igisl, igcs, igcd, igs, igd, igb) = (
            igidl * nf,
            igisl * nf,
            igcs * nf,
            igcd * nf,
            igs * nf,
            igd * nf,
            igb * nf,
        );

        // ---- charges
        let mut qgate;
        let mut qbulk;
        let mut qdrn;
        let mut qsrc;
        let phis_ = phis;
        let ch_on = self.xpart >= 0.0;
        if !ch_on {
            qgate = z;
            qbulk = z;
            qdrn = z;
        } else if self.capmod == 0 {
            let vbseff_cv = if vbseff.v < 0.0 { vbs_a } else { p.phi - phis_ };
            let vfb = p.vfbcv;
            let vth_c = p.k1ox * sqrt_phis + (vfb + p.phi);
            let vgst_c = vgs_eff - vth_c;
            let cox_wl = coxe * p.weffcv * p.leffcv * nf;
            let arg1 = vgs_eff - vbseff_cv - vfb;
            if arg1.v <= 0.0 {
                qgate = arg1 * cox_wl;
                qbulk = -qgate;
                qdrn = z;
            } else if vgst_c.v <= 0.0 {
                let t1 = 0.5 * p.k1ox;
                let t2 = (arg1 + t1 * t1).sqrt();
                qgate = (t2 - t1) * (cox_wl * p.k1ox);
                qbulk = -qgate;
                qdrn = z;
            } else {
                let one_third = cox_wl / 3.0;
                let two_third = 2.0 * one_third;
                let abulk_cv = abulk0_q * p.abulkcvfactor;
                let vdsat_c = vgst_c / abulk_cv;
                let vds = vds_a;
                let qg_sat = |vd_sat: D| (vgs_eff - vfb - p.phi - vd_sat / 3.0) * cox_wl;
                if self.xpart > 0.5 {
                    if vdsat_c.v <= vds.v {
                        qgate = qg_sat(vdsat_c);
                        let t2 = -two_third * vgst_c;
                        qbulk = -(qgate + t2);
                        qdrn = z;
                    } else {
                        let alphaz = vgst_c / vdsat_c;
                        let t1 = 2.0 * vdsat_c - vds;
                        let t2 = vds / (3.0 * t1);
                        let t3 = t2 * vds;
                        let t9 = 0.25 * cox_wl;
                        let t4 = t9 * alphaz;
                        let t7 = 2.0 * vds - t1 - 3.0 * t3;
                        let t8 = t3 - t1 - 2.0 * vds;
                        qgate = (vgs_eff - vfb - p.phi - 0.5 * (vds - t3)) * cox_wl;
                        let t10 = t4 * t8;
                        qdrn = t4 * t7;
                        qbulk = -(qgate + qdrn + t10);
                    }
                } else if self.xpart < 0.5 {
                    if vds.v >= vdsat_c.v {
                        qgate = qg_sat(vdsat_c);
                        let t2 = -two_third * vgst_c;
                        qbulk = -(qgate + t2);
                        qdrn = 0.4 * t2;
                    } else {
                        let alphaz = vgst_c / vdsat_c;
                        let t1 = 2.0 * vdsat_c - vds;
                        let t2 = vds / (3.0 * t1);
                        let t3 = t2 * vds;
                        let t9 = 0.25 * cox_wl;
                        let t4 = t9 * alphaz;
                        qgate = (vgs_eff - vfb - p.phi - 0.5 * (vds - t3)) * cox_wl;
                        let t6 = 8.0 * vdsat_c * vdsat_c - 6.0 * vdsat_c * vds + 1.2 * vds * vds;
                        let t8 = t2 / t1;
                        let t7 = vds - t1 - t8 * t6;
                        qdrn = t4 * t7;
                        let t7 = 2.0 * (t1 + t3);
                        qbulk = -(qgate - t4 * t7);
                    }
                } else if vds.v >= vdsat_c.v {
                    qgate = qg_sat(vdsat_c);
                    let t2 = -two_third * vgst_c;
                    qbulk = -(qgate + t2);
                    qdrn = 0.5 * t2;
                } else {
                    let alphaz = vgst_c / vdsat_c;
                    let t1 = 2.0 * vdsat_c - vds;
                    let t2 = vds / (3.0 * t1);
                    let t3 = t2 * vds;
                    let t9 = 0.25 * cox_wl;
                    let t4 = t9 * alphaz;
                    qgate = (vgs_eff - vfb - p.phi - 0.5 * (vds - t3)) * cox_wl;
                    let t7 = t1 + t3;
                    qdrn = -t4 * t7;
                    qbulk = -(qgate + qdrn + qdrn);
                }
            }
        } else {
            let vbseff_cv = if vbseff.v < 0.0 {
                vbseff
            } else {
                p.phi - phis_
            };
            let cox_wl = coxe * p.weffcv * p.leffcv * nf;
            let vgsteff_cv = if self.cvchargemod == 0 {
                let noff = nn * p.noff;
                let t0 = noff * vtm;
                let vgst_n = (vgst - p.voffcv) / t0;
                if vgst_n.v > EXP_THR {
                    vgst - p.voffcv
                } else if vgst_n.v < -EXP_THR {
                    t0 * (1.0 + MIN_EXP).ln()
                } else {
                    t0 * (1.0 + vgst_n.exp()).ln()
                }
            } else {
                let t0 = nn * vtm;
                let t1 = vgst * p.mstarcv;
                let t2 = t1 / t0;
                let t10 = if t2.v > EXP_THR {
                    t1
                } else if t2.v < -EXP_THR {
                    nn * (vtm * (1.0 + MIN_EXP).ln())
                } else {
                    nn * (vtm * (1.0 + t2.exp()).ln())
                };
                let t1 = p.voffcbncv - (1.0 - p.mstarcv) * vgst;
                let t2 = t1 / t0;
                let t9 = if t2.v < -EXP_THR {
                    p.mstarcv + nn * (coxe * MIN_EXP / p.cdep0)
                } else if t2.v > EXP_THR {
                    p.mstarcv + nn * (coxe * MAX_EXP / p.cdep0)
                } else {
                    p.mstarcv + nn * (t2.exp() * (coxe / p.cdep0))
                };
                t10 / t9
            };
            let vgsteff_c = vgsteff_cv;
            let abulk_cv = abulk0_q * p.abulkcvfactor;
            let vds = vds_a;
            if self.capmod == 1 {
                let vfb = self.vfbzb;
                let v3 = vfb - vgs_eff + vbseff_cv - DELTA_3;
                let t0 = if vfb <= 0.0 {
                    (v3 * v3 - 4.0 * DELTA_3 * vfb).sqrt()
                } else {
                    (v3 * v3 + 4.0 * DELTA_3 * vfb).sqrt()
                };
                let vfbeff = if self.legacy_cv1 { D::c(vfb) } else { vfb - 0.5 * (v3 + t0) };
                let qac0 = cox_wl * (vfbeff - vfb);
                let t0 = 0.5 * p.k1ox;
                let t3 = vgs_eff - vfbeff - vbseff_cv - vgsteff_c;
                let t1 = if p.k1ox == 0.0 {
                    z
                } else if t3.v < 0.0 {
                    t3 / p.k1ox + t0
                } else {
                    (t3 + t0 * t0).sqrt()
                };
                let qsub0 = cox_wl * p.k1ox * (t1 - t0);
                let vdsat_cv = vgsteff_c / abulk_cv;
                // BSIM3 CAPMOD=1 uses a sharp saturation boundary.
                // The linear-region charge polynomial at Vdsat gives
                // the saturation partition for all three XPART cases.
                let vdseff_c = if self.legacy_cv1 {
                    if vds.v > vdsat_cv.v { vdsat_cv } else { vds }
                } else { vdseff_cv(vdsat_cv, vds) };
                let t0 = abulk_cv * vdseff_c;
                let t1 = 12.0 * (vgsteff_c - 0.5 * t0 + 1.0e-20);
                let t2 = vdseff_c / t1;
                let t3 = t0 * t2;
                qgate = cox_wl * (vgsteff_c - 0.5 * vdseff_c + t3);
                let t7 = 1.0 - abulk_cv;
                qbulk = cox_wl * t7 * (0.5 * vdseff_c - t3);
                if self.xpart > 0.5 {
                    let t1d = t1 + t1;
                    qsrc = -cox_wl * (0.5 * vgsteff_c + 0.25 * t0 - t0 * t0 / t1d);
                } else if self.xpart < 0.5 {
                    let t1d = t1 / 12.0;
                    let t2 = 0.5 * cox_wl / (t1d * t1d);
                    let t3 = vgsteff_c
                        * (2.0 * t0 * t0 / 3.0 + vgsteff_c * (vgsteff_c - 4.0 * t0 / 3.0))
                        - 2.0 * t0 * t0 * t0 / 15.0;
                    qsrc = -t2 * t3;
                } else {
                    qsrc = -0.5 * (qgate + qbulk);
                }
                qgate = qgate + qac0 + qsub0;
                qbulk = qbulk - (qac0 + qsub0);
                qdrn = -(qgate + qbulk + qsrc);
            } else {
                let vfbzb = self.vfbzb;
                let v3 = vfbzb - vgs_eff + vbseff_cv - DELTA_3;
                let t0 = if vfbzb <= 0.0 {
                    (v3 * v3 - 4.0 * DELTA_3 * vfbzb).sqrt()
                } else {
                    (v3 * v3 + 4.0 * DELTA_3 * vfbzb).sqrt()
                };
                let vfbeff = vfbzb - 0.5 * (v3 + t0);
                let cox = self.coxp;
                let tox = 1.0e8 * self.toxp;
                let t0 = (vgs_eff - vbseff_cv - vfbzb) / tox;
                let tmp = t0 * p.acde;
                let mut tcen = if tmp.v > -EXP_THR && tmp.v < EXP_THR {
                    tmp.exp() * p.ldeb
                } else if tmp.v <= -EXP_THR {
                    cst(p.ldeb * MIN_EXP)
                } else {
                    cst(p.ldeb * MAX_EXP)
                };
                let link = 1.0e-3 * self.toxp;
                let v3 = p.ldeb - tcen - link;
                let v4 = (v3 * v3 + 4.0 * link * p.ldeb).sqrt();
                tcen = p.ldeb - 0.5 * (v3 + v4);
                let ccen = epssub / tcen;
                let t2 = cox / (ccen + cox);
                let coxeff = t2 * ccen;
                let cox_wl_cen = cox_wl * coxeff / coxe;
                let qac0 = cox_wl_cen * (vfbeff - vfbzb);
                let t0 = 0.5 * p.k1ox;
                let t3 = vgs_eff - vfbeff - vbseff_cv - vgsteff_c;
                let t1 = if p.k1ox == 0.0 {
                    z
                } else if t3.v < 0.0 {
                    t3 / p.k1ox + t0
                } else {
                    (t3 + t0 * t0).sqrt()
                };
                let qsub0 = cox_wl_cen * p.k1ox * (t1 - t0);
                let (denomi, t0) = if p.k1ox <= 0.0 {
                    (0.25 * p.moin * vtm, 0.5 * p.sqrtphi)
                } else {
                    (p.moin * vtm * p.k1ox * p.k1ox, p.k1ox * p.sqrtphi)
                };
                let t1 = 2.0 * t0 + vgsteff_c;
                let delta_phi = (1.0 + t1 * vgsteff_c / denomi).ln() * vtm;
                let t0 = vgsteff_c - delta_phi - 0.001;
                let t1 = (t0 * t0 + vgsteff_c * 0.004).sqrt();
                // BSIM3 3.2 does not keep this overdrive positive.
                let early = legacy && self.revision < 330;
                let vgdp = if early { vgsteff_c - delta_phi } else { 0.5 * (t0 + t1) };
                let tox2 = tox + tox;
                let field = if legacy {
                    let offset = 4.0 * (vth - self.vfbzb - p.phi);
                    if offset.v < 0.0 {
                        cst(1e-20)
                    } else {
                        offset
                    }
                } else {
                    cst(self.vtfbphi2)
                };
                let t0 = (vgsteff_c + field) / tox2;
                let tmp = (t0.ln() * (self.bdos * 0.7)).exp();
                let t1 = 1.0 + tmp;
                let tcen2 = self.ados * 1.9e-9 / t1;
                let ccen2 = epssub / tcen2;
                let t0 = cox / (ccen2 + cox);
                let coxeff2 = t0 * ccen2;
                let cox_wl_cen2 = cox_wl * coxeff2 / coxe;
                let vdsat_cv = vgdp / abulk_cv;
                let mut vdseff_c = vdseff_cv(vdsat_cv, vds);
                // BSIM3 uses the unattenuated saturation-voltage partial
                // for the body factor in the high-drain smoothing branch.
                if legacy && !early && vdsat_cv.v < vds.v + DELTA_4 && vds.v != 0.0 {
                    let slope = (vdseff_c.v - vdsat_cv.v) / abulk_cv.v;
                    vdseff_c = vdseff_c + (abulk_cv - abulk_cv.v) * slope;
                }
                let t0 = abulk_cv * vdseff_c;
                let t1 = vgdp;
                let t2 = 12.0 * (t1 - 0.5 * t0 + 1.0e-20);
                let t3 = t0 / t2;
                qgate = cox_wl_cen2 * (t1 - t0 * (0.5 - t3));
                let t7 = 1.0 - abulk_cv;
                qbulk = cox_wl_cen2 * t7 * (0.5 * vdseff_c - t0 * vdseff_c / t2);
                if self.xpart > 0.5 {
                    qsrc = -cox_wl_cen2 * (t1 / 2.0 + t0 / 4.0 - 0.5 * t0 * t0 / t2);
                } else if self.xpart < 0.5 {
                    let t2d = t2 / 12.0;
                    let t3 = 0.5 * cox_wl_cen2 / (t2d * t2d);
                    let t4 = t1 * (2.0 * t0 * t0 / 3.0 + t1 * (t1 - 4.0 * t0 / 3.0))
                        - 2.0 * t0 * t0 * t0 / 15.0;
                    qsrc = -t3 * t4;
                } else {
                    qsrc = -0.5 * qgate;
                }
                qgate = qgate + qac0 + qsub0 - qbulk;
                qbulk = qbulk - (qac0 + qsub0);
                qdrn = -(qgate + qbulk + qsrc);
            }
        }
        // Intrinsic charges use the oriented channel before overlap and
        // junction charge. The BSIM3 charge probes use the terminal state.
        let intrinsic = (qgate, qdrn, qbulk);
        let inversion = (qgate + qbulk).v;
        // overlap and fringing charges
        let vgdx = if self.rgatemod == 3 { vgmd } else { vgd };
        let vgsx = if self.rgatemod == 3 { vgms } else { vgs };
        let (mut qgdo, mut qgso);
        if self.capmod == 0 {
            qgdo = vgdx * p.cgdo;
            qgso = vgsx * p.cgso;
        } else {
            let ov = |vx: D, cgxo: f64, cgxl: f64, ckappa: f64| -> D {
                if self.legacy_cv1 {
                    let fringe = p.weffcv * cgxl;
                    return if vx.v >= 0. {
                        vx * (cgxo + fringe)
                    } else {
                        vx * cgxo - 0.5 * fringe * ckappa * ((1. - 4. * vx / ckappa).sqrt() - 1.)
                    };
                }
                let t0 = vx + DELTA_1;
                let t1 = (t0 * t0 + 4.0 * DELTA_1).sqrt();
                let t2 = 0.5 * (t0 - t1);
                let t3 = p.weffcv * cgxl;
                let t4 = (1.0 - 4.0 * t2 / ckappa).sqrt();
                vx * (cgxo + t3) - t3 * (t2 + 0.5 * ckappa * (t4 - 1.0))
            };
            qgdo = ov(vgdx, p.cgdo, p.cgdl, p.ckappad);
            qgso = ov(vgsx, p.cgso, p.cgsl, p.ckappas);
        }
        if nf != 1.0 {
            qgdo = qgdo * nf;
            qgso = qgso * nf;
        }
        let mut qgmid = z;
        {
            if fwd {
                qdrn = qdrn - qgdo;
                if self.rgatemod == 3 {
                    let qgmb = vgmb * p.cgbo;
                    qgmid = qgdo + qgso + qgmb;
                    qbulk = qbulk - qgmb;
                    qsrc = -(qgate + qgmid + qbulk + qdrn);
                } else {
                    let qgb = vgb * p.cgbo;
                    qgate = qgate + qgdo + qgso + qgb;
                    qbulk = qbulk - qgb;
                    qsrc = -(qgate + qbulk + qdrn);
                }
            } else {
                qsrc = qdrn - qgso;
                if self.rgatemod == 3 {
                    let qgmb = vgmb * p.cgbo;
                    qgmid = qgdo + qgso + qgmb;
                    qbulk = qbulk - qgmb;
                    qdrn = -(qgate + qgmid + qbulk + qsrc);
                } else {
                    let qgb = vgb * p.cgbo;
                    qgate = qgate + qgdo + qgso + qgb;
                    qbulk = qbulk - qgb;
                    qdrn = -(qgate + qbulk + qsrc);
                }
            }
        }
        // junction charges
        let qbs = jct_charge(vbs_jct, &self.cap_s, &self.sjct_phi, &self.sjct_mj);
        let qbd = jct_charge(vbd_jct, &self.cap_d, &self.djct_phi, &self.djct_mj);
        let q_d = qdrn - qbd;
        let q_s = qsrc - qbs;
        let q_b = if rbody { qbulk } else { qbulk + qbd + qbs };

        // ---- node currents (n-type frame, positive into the device) and charges
        let (id_node, is_node) = if fwd {
            (self.n_dp, self.n_sp)
        } else {
            (self.n_sp, self.n_dp)
        };
        let mi = self.mult_i * self.m;
        let mq = self.mult_q * self.m;
        let mut i = vec![z; n];
        let mut q = vec![z; n];
        let (n_dp, n_sp, n_gp, n_bp) = (self.n_dp, self.n_sp, self.n_gp, self.n_bp);
        if let Some(point) = saved {
            point.channel(cd, ty * mi, n_gp, id_node, Some(n_bp));
            point.put("id", cd.v * mi, "A");
            point.put("vth", von.v, "V");
            point.put("vdsat", vdsat.v, "V");
            let (drain_current, by_source, by_drain) = if fwd {
                (cd + csub - cbd + igidl, igcs, igcd)
            } else {
                (cd + cbd - igidl, igcd, igcs)
            };
            point.tested = vec![
                drain_current,
                cbs + cbd - igidl - igisl - csub,
                igs + by_source,
                igd + by_drain,
                igb,
                (vt(self.n_s) - vsp) * gstot,
                (vt(self.n_d) - vdp) * gdtot,
            ];
            let (gate, drain, bulk) = intrinsic;
            point.put("cgg", gate.g[n_gp] * ty * mq, "F");
            point.put("cgd", gate.g[id_node] * ty * mq, "F");
            point.put("cgs", gate.g[is_node] * ty * mq, "F");
            let (qg, qd, qb) = if legacy {
                (qgate.v, q_d.v, q_b.v)
            } else {
                point.put("qs", -(gate.v + drain.v + bulk.v) * mq, "C");
                (gate.v, drain.v, bulk.v)
            };
            point.put("qg", qg * mq, "C");
            point.put("qd", qd * mq, "C");
            point.put("qb", qb * mq, "C");
        }
        let sc = ty * mi;
        bump(&mut i, id_node, cd * sc);
        bump(&mut i, is_node, -cd * sc);
        bump(&mut i, id_node, csub * sc);
        bump(&mut i, n_bp, -csub * sc);
        bump(&mut i, n_dp, igidl * sc);
        bump(&mut i, n_bp, -igidl * sc);
        bump(&mut i, n_sp, igisl * sc);
        bump(&mut i, n_bp, -igisl * sc);
        bump(&mut i, n_gp, (igcs + igcd + igs + igd + igb) * sc);
        bump(&mut i, is_node, -igcs * sc);
        bump(&mut i, id_node, -igcd * sc);
        bump(&mut i, n_sp, -igs * sc);
        bump(&mut i, n_dp, -igd * sc);
        bump(&mut i, n_bp, -igb * sc);
        let bs_node = if rbody { self.n_sb } else { n_bp };
        let bd_node = if rbody { self.n_db } else { n_bp };
        bump(&mut i, n_sp, -cbs * sc);
        bump(&mut i, bs_node, cbs * sc);
        bump(&mut i, n_dp, -cbd * sc);
        bump(&mut i, bd_node, cbd * sc);
        // series resistors and the gate / body networks (terminal voltages are real)
        let mut elems: Vec<(usize, usize, D)> = Vec::new();
        if self.rdsmod == 0 {
            elems.push((self.n_d, n_dp, cst(self.gdpr / lam)));
            elems.push((self.n_s, n_sp, cst(self.gspr / lam)));
        } else {
            elems.push((self.n_d, n_dp, gdtot));
            elems.push((self.n_s, n_sp, gstot));
        }
        match self.rgatemod {
            1 => elems.push((self.n_g, n_gp, cst(self.grgeltd / lam))),
            2 => elems.push((self.n_g, n_gp, gcrg)),
            3 => {
                elems.push((self.n_g, self.n_gm, cst(self.grgeltd / lam)));
                elems.push((self.n_gm, n_gp, gcrg));
            }
            _ => {}
        }
        if rbody {
            let gl = |g: f64| cst(g / lam);
            elems.push((self.n_db, self.n_bp, gl(self.grbpd)));
            elems.push((self.n_db, self.n_b, gl(self.grbdb)));
            elems.push((self.n_bp, self.n_b, gl(self.grbpb)));
            elems.push((self.n_bp, self.n_sb, gl(self.grbps)));
            elems.push((self.n_sb, self.n_b, gl(self.grbsb)));
        }
        for (a, b, g) in elems {
            if a != b {
                let cur = (v[a] - v[b]) * g * mi;
                bump(&mut i, a, cur);
                bump(&mut i, b, -cur);
            }
        }
        // charges
        let scq = ty * mq;
        bump(&mut q, n_gp, qgate * scq);
        if self.rgatemod == 3 {
            bump(&mut q, self.n_gm, qgmid * scq);
        }
        bump(&mut q, n_dp, q_d * scq);
        bump(&mut q, n_sp, q_s * scq);
        bump(&mut q, n_bp, q_b * scq);
        if rbody {
            bump(&mut q, self.n_db, qbd * scq);
            bump(&mut q, self.n_sb, qbs * scq);
        }

        // ---- noise sources
        let mut src = Vec::new();
        if noise {
            let kt4 = 4.0 * KBOLTZ * self.temp;
            let mut push = |p_: usize, q_: usize, white: f64, flick: Option<(f64, f64)>| {
                if p_ != q_ && (white > 0.0 || flick.is_some()) {
                    src.push(Src {
                        p: p_,
                        q: q_,
                        white,
                        flick,
                    });
                }
            };
            let (mut gspr, mut gdpr) = if self.rdsmod == 0 {
                (self.gspr, self.gdpr)
            } else {
                (gstot.v, gdtot.v)
            };
            let grdsw = if rds.v > 0.0 { nf / rds.v } else { 0.0 };
            let tmp_r = if self.tnoimod == 0 && self.rdsmod == 0 && grdsw > 0.0 {
                1.0 / grdsw
            } else {
                0.0
            };
            let idov = idov_vds * nf;
            let gm = cd.g[n_gp] * ty;
            let gmbs = cd.g[n_bp] * ty;
            let gds = cd.g[id_node] * ty;
            let (mut npart_beta, mut npart_theta) = (0.0, 0.0);
            if self.tnoimod == 1 {
                let t5 = (vgsteff.v / esat_l.v).powi(2);
                npart_beta = self.rnoia * (1.0 + t5 * self.tnoia * leff);
                npart_theta = self.rnoib * (1.0 + t5 * self.tnoib * leff);
                if npart_theta > 0.9 {
                    npart_theta = 0.9;
                }
                if npart_theta > 0.9 * npart_beta {
                    npart_theta = 0.9 * npart_beta;
                }
                if vds.v >= 0.0 {
                    gspr *= 1.0 + npart_theta * npart_theta * gspr / idov;
                } else {
                    gdpr *= 1.0 + npart_theta * npart_theta * gdpr / idov;
                }
            }
            push(self.n_dp, self.n_d, kt4 * gdpr * mi, None);
            push(self.n_sp, self.n_s, kt4 * gspr * mi, None);
            match self.rgatemod {
                1 => push(n_gp, self.n_g, kt4 * self.grgeltd * mi, None),
                2 => {
                    let t0 = 1.0 + self.grgeltd / gcrg.v;
                    push(n_gp, self.n_g, kt4 * self.grgeltd * mi / (t0 * t0), None);
                }
                3 => push(self.n_gm, self.n_g, kt4 * self.grgeltd * mi, None),
                _ => {}
            }
            if rbody {
                let (db, bp, sb, b) = (self.n_db, self.n_bp, self.n_sb, self.n_b);
                if self.bodymode == 5 {
                    push(bp, sb, kt4 * self.grbps * mi, None);
                    push(bp, db, kt4 * self.grbpd * mi, None);
                    push(bp, b, kt4 * self.grbpb * mi, None);
                    push(b, sb, kt4 * self.grbsb * mi, None);
                    push(b, db, kt4 * self.grbdb * mi, None);
                } else if self.bodymode == 3 {
                    push(bp, sb, kt4 * self.grbps * mi, None);
                    push(bp, db, kt4 * self.grbpd * mi, None);
                    push(bp, b, kt4 * self.grbpb * mi, None);
                } else {
                    push(bp, b, kt4 * self.grbpb * mi, None);
                }
            }
            // channel thermal noise
            if matches!(self.bsim3_noise, Some(1 | 3)) {
                push(
                    self.n_dp,
                    self.n_sp,
                    kt4 * mi * (gm + gmbs + gds).abs() * 2.0 / 3.0,
                    None,
                );
            } else if matches!(self.bsim3_noise, Some(5 | 6)) {
                let bias = vds.v.min(vdsat.v) / vdsat.v;
                push(
                    self.n_dp,
                    self.n_sp,
                    kt4 * mi * (3.0 - bias) * (gm + gmbs + gds).abs() / 3.0,
                    None,
                );
            } else if self.tnoimod == 0 {
                let abulk_q = abulk0_q.v * p.abulkcvfactor;
                let vdsat_q = cst(vgsteff.v / abulk_q);
                let vdseff_q = vdseff_cv(vdsat_q, cst(vds_a.v)).v;
                let t0 = abulk_q * vdseff_q;
                let t1 = 12.0 * (vgsteff.v - 0.5 * t0 + 1.0e-20);
                let t2 = vdseff_q / t1;
                let t3 = t0 * t2;
                let qinv =
                    coxeff.v * p.weffcv * nf * p.leffcv * (vgsteff.v - 0.5 * t0 + abulk_q * t3);
                let t0 = ueff.v * if legacy { inversion.abs() } else { qinv.abs() };
                // BSIM3 counts the series resistance from release 3.2.4 on.
                let series = if legacy && self.revision < 324 { 0.0 } else { tmp_r };
                let t1 = t0 * series + p.leff * p.leff;
                push(
                    self.n_dp,
                    self.n_sp,
                    kt4 * (t0 / t1) * self.ntnoi * mi,
                    None,
                );
            } else if self.tnoimod == 2 {
                // Integrals of the channel noise, induced gate noise and
                // cross spectral density along the inversion layer. Use
                // normalized charge ratios to avoid large powers near cutoff.
                let drop = vdseff.v * abov_vgst2vtm.v;
                let sum = 2. - drop;
                let inv = 1. / (sum + 2. * abulk_stored.v * vtm / vgsteff.v);
                let ratio = drop * inv;
                let transport = 1. + vdseff.v / esat_l.v;
                let gamma = (0.5 * sum + drop * ratio / 6.) / transport;
                let delta = transport.powi(3) / 6.
                    * (sum * inv.powi(2)
                        - (5. * sum * inv + 1.) * inv * ratio.powi(2) / 15.
                        + ratio.powi(4) * inv / 9.);
                let epsilon = transport * ratio * (1. - ratio.powi(2) / 3.) / 6.;
                let field = leff * (vgsteff.v / esat_l.v).powi(2);
                let partition = |r: f64, t: f64| r * (1. + t * field);
                let rho = if gamma * delta > 0. {
                    (2.5316 * partition(self.rnoic, self.tnoic) * epsilon
                        / (gamma * delta).sqrt()).clamp(0., 1.)
                } else {
                    1.
                };
                let gamma = gamma * 3. * partition(self.rnoia, self.tnoia).powi(2);
                let delta = delta * 3.75 * partition(self.rnoib, self.tnoib).powi(2);
                let gd0 = nf * beta.v * vgsteff.v / (1. + gche.v * rds.v);
                let density = kt4 * mi * gamma * gd0;
                if let Some(slot) = pair.filter(|_| gamma > 0. && delta > 0. && gd0 > 0.) {
                    let capacitance = coxeff.v * p.weffcv * nf * p.leffcv;
                    *slot = Some(super::InducedGate {
                        drain: id_node,
                        gate: n_gp,
                        source: is_node,
                        density,
                        rho,
                        tau: capacitance / gd0 * (delta / gamma).sqrt(),
                    });
                    push(id_node, is_node, density * (1. - rho * rho), None);
                } else {
                    // The static terminal response contains the entire
                    // zero-frequency channel spectrum.
                    push(id_node, is_node, density, None);
                }
            } else {
                let t0 = (gm + gmbs + gds).powi(2);
                let igsquare = npart_theta * npart_theta * t0 / idov;
                let t1 = npart_beta * (gm + gmbs) + gds;
                let t2 = t1 * t1 / idov;
                push(self.n_dp, self.n_sp, kt4 * (t2 - igsquare) * mi, None);
            }
            // flicker noise
            let mfn = self.mult_fn * self.m;
            let cdv = cd.v;
            if self.fnoimod == 0 {
                let coef = mfn * self.kf * (self.af * cdv.abs().max(N_MINLOG).ln()).exp()
                    / (leff * leff * coxe);
                push(self.n_dp, self.n_sp, 0.0, Some((coef, self.ef)));
            } else if legacy && self.revision < 324 {
                // Charges come from the bias itself. Weak inversion joins it to
                // the subthreshold density 0.1 V above the threshold.
                let thermal = 8.62e-5 * self.temp;
                let area = 1e8 * p.weff * leff * leff;
                let current = cdv.abs();
                let strong = |vgs: f64| {
                    let (vds, vdsat) = (vds_a.v, vdsat.v);
                    let clamped = self.revision == 323 && self.em <= 0.0;
                    let shortening = if vds > vdsat && !clamped {
                        let field = 2.0 * self.vsattemp / ueff.v;
                        let ratio = ((vds - vdsat) / p.litl + self.em) / field;
                        p.litl * ratio.max(N_MINLOG).ln()
                    } else {
                        0.0
                    };
                    let drive = vgs - von.v;
                    let source = (coxe * drive / CHARGE).max(0.0);
                    let drain = (coxe * (drive - vds.min(vdsat)) / CHARGE).max(0.0);
                    let traps = self.noia * ((source + 2e14) / (drain + 2e14)).max(N_MINLOG).ln()
                        + self.noib * (source - drain)
                        + self.noic * 0.5 * (source * source - drain * drain);
                    let edge = self.noia + self.noib * drain + self.noic * drain * drain;
                    CHARGE * CHARGE * thermal * current * ueff.v / (1e8 * coxe * leff * leff)
                        * traps
                        + thermal * current * current / area * shortening * edge
                            / (drain + 2e14).powi(2)
                };
                let start = von.v + 0.1;
                let density = if vgs_a.v >= start {
                    strong(vgs_a.v)
                } else {
                    let limit = strong(start);
                    let weak = self.noia * thermal / (p.weff * leff * 4e36) * current * current;
                    if weak + limit > 0.0 { limit * weak / (weak + limit) } else { 0.0 }
                };
                push(self.n_dp, self.n_sp, 0.0, Some((mfn * density, self.ef)));
            } else {
                let leff_n = leff - 2.0 * self.lintnoi;
                let leffsq = leff_n * leff_n;
                let cdabs = cdv.abs();
                let esat_n = 2.0 * self.vsattemp / ueff.v;
                let del_clm = if self.em <= 0.0 {
                    0.0
                } else {
                    let t0 = (((vds_a.v - vdseff.v) / p.litl) + self.em) / esat_n;
                    let shortening = p.litl * t0.max(N_MINLOG).ln();
                    if self.revision == 324 { shortening } else { shortening.max(0.0) }
                };
                let thermal = if legacy { 8.62e-3 } else { KBOLTZ };
                let nstar = if legacy { 2.0e14 } else { nstar };
                let t1 = CHARGE * CHARGE * thermal * cdabs * self.temp * ueff.v;
                let t2 = 1.0e10 * abulk_stored.v * coxe * leffsq;
                let n0 = coxe * vgsteff.v / CHARGE;
                let nl = coxe * vgsteff.v * (1.0 - abov_vgst2vtm.v * vdseff.v) / CHARGE;
                let t3 = self.noia * ((n0 + nstar) / (nl + nstar)).max(N_MINLOG).ln();
                let t4 = self.noib * (n0 - nl);
                let t5 = self.noic * 0.5 * (n0 * n0 - nl * nl);
                let t6 = thermal * self.temp * cdabs * cdabs;
                let t7 = 1.0e10 * leffsq * p.weff * nf;
                let t8 = self.noia + self.noib * nl + self.noic * nl * nl;
                let t9 = (nl + nstar) * (nl + nstar);
                let ssi = t1 / t2 * (t3 + t4 + t5) + t6 / t7 * del_clm * t8 / t9;
                let t10 = self.noia * thermal * self.temp;
                let t11 = p.weff * nf * leff * 1.0e10 * nstar * nstar;
                let swi = t10 / t11 * cdv * cdv;
                let tt = swi + ssi;
                let coef = if tt > 0.0 {
                    mfn * (ssi * swi) / tt
                } else {
                    0.0
                };
                push(self.n_dp, self.n_sp, 0.0, Some((coef, self.ef)));
            }
            // gate shot noise
            let (i_gs, i_gd) = if fwd {
                (igs.v + igcs.v, igd.v + igcd.v)
            } else {
                (igs.v + igcd.v, igd.v + igcs.v)
            };
            push(n_gp, n_sp, 2.0 * CHARGE * (mi * i_gs).abs(), None);
            push(n_gp, n_dp, 2.0 * CHARGE * (mi * i_gd).abs(), None);
            push(n_gp, n_bp, 2.0 * CHARGE * (mi * igb.v).abs(), None);
        }
        // The channel relaxation rate is shared by both NQS modes.
        // The transient state tracks the deficit in coulombs, scaled to
        // volts for the solver. Overlap and junction charges remain local.
        let rate = |elm: f64| {
            let length = p.leffcv;
            let oxide = coxe * p.weffcv * length;
            if legacy {
                let inversion = intrinsic.0 + intrinsic.2;
                let magnitude = if inversion.v < 0. { -inversion } else { inversion };
                // BSIM3 3.3 recomputes tconst with the lateral length
                // correction from vfbzb. Diffusion uses the CV length.
                let lateral = (1. + p.lpe0 / p.leff).sqrt();
                (magnitude * (elm / (oxide * lateral)) + 16. * vtm / (length * length)) * self.u0temp
            } else {
                gcrg / (oxide * nf)
            }
        };
        if let Some((state, elm)) = self.deficit {
            i[state] = v[state];
            if !ac {
                let (gate, drain, bulk) = intrinsic;
                let channel = -(gate + bulk);
                let threshold = 1e-5 * coxe * p.weffcv * nf * p.leffcv;
                let fraction = if channel.v.abs() > threshold {
                    drain / channel
                } else if self.xpart < 0.5 {
                    D::c(0.4)
                } else if self.xpart > 0.5 {
                    z
                } else {
                    D::c(0.5)
                };
                let deficit = v[state] * 1e-9;
                let flux = deficit * rate(elm);
                i[state] = flux;
                q[state] = deficit - channel * ty;
                bump(&mut i, n_gp, -flux * mq);
                bump(&mut i, id_node, flux * fraction * mq);
                bump(&mut i, is_node, flux * (1. - fraction) * mq);
                bump(&mut q, n_gp, -gate * scq);
                bump(&mut q, n_bp, -bulk * scq);
                bump(&mut q, id_node, -drain * scq);
                bump(&mut q, is_node, (drain - channel) * scq);
            }
        }
        if let Some((drain, source, elm)) = self.relaxation {
            // Two internal currents implement the complex channel response
            // (I + sQ) / (1 + s*tau) without evaluating a complex derivative.
            // DC and transient analyses keep their quasi-static equations.
            i[drain] = v[drain];
            i[source] = v[source];
            if ac {
                let (gate_q, drain_q, bulk_q) = intrinsic;
                let source_q = -(gate_q + drain_q + bulk_q);
                let tau = 1. / rate(elm).v;
                for (state, pin, current, charge) in [
                    (drain, id_node, cd, drain_q),
                    (source, is_node, -cd, source_q),
                ] {
                    i[state] = i[state] - current * sc;
                    let stored = v[state] * tau;
                    q[state] = stored - charge * scq;
                    bump(&mut q, pin, -stored);
                    bump(&mut q, n_gp, stored);
                }
            }
        }
        let _ = (cclm, fgche2, vgb);
        // The charges of one device, because `mult_q` can be zero.
        let mut track = vec![q_b.v, qgate.v, q_d.v];
        if self.deficit.is_some() && !ac {
            let (gate, drain, bulk) = intrinsic;
            track[0] -= bulk.v;
            track[1] -= gate.v;
            track[2] -= if id_node == n_dp {
                drain.v
            } else {
                -(gate + bulk + drain).v
            };
        }
        if !legacy {
            if let Some((state, _)) = self.deficit {
                track.push(v[state].v * 1e-9);
            }
            if rbody {
                track.extend([qbs.v, qbd.v]);
            }
            if self.rgatemod == 3 {
                track.push(qgmid.v);
            }
        }
        Out { i, q, track, src }
    }
}
