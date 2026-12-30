// BSIM4 4.8.3 portions Copyright (c) 2025 University of California.
// Licensed under ECL-2.0. See THIRD_PARTY.txt for attribution and terms.
// Modified by Tokito for Rust, automatic differentiation and solver integration.
// Model and instance processing (parameter defaults, size dependence, temperature).

pub(super) fn build(
    d: &Device,
    temp_c: f64,
    tnom_c: f64,
    label: &str,
    nmos: bool,
) -> Result<Core, String> {
    let what = label;
    need(d.nodes.len() - d.internal == 4, || {
        format!(
            "{what}: a MOSFET has 4 terminals (d g s b), got {}",
            d.nodes.len() - d.internal
        )
    })?;
    let mut mparams = d.model.params.clone();
    let legacy = matches!(mparams.remove("level"), Some(8.0 | 49.0));
    let legacy_cv1 = legacy && mparams.get("capmod") == Some(&1.);
    let elm = if legacy { mparams.remove("elm").unwrap_or(5.) } else { 0. };
    need(elm >= 0., || format!("{what}: elm must be nonnegative"))?;
    // The digit after 3.2 selects a release, and 3.2 stands for every other one.
    let revision = if legacy {
        let version = mparams.remove("version").unwrap_or(3.3);
        need((3.2..3.4).contains(&version), || {
            format!("{what}: BSIM3 version {version} is not supported, use 3.2 or 3.3")
        })?;
        match (version * 100. + 1e-6) as u16 {
            330.. => 330,
            digit @ 322..=324 => digit,
            _ => 320,
        }
    } else {
        0
    };
    let bsim3_noise = if legacy {
        // BSIM3 uses one threshold for both body diodes. Zero selects
        // the unrestricted junction exponential, without tangent limiting.
        if let Some(limit) = mparams.remove("ijth") {
            need(limit >= 0., || format!("{what}: ijth must be nonnegative"))?;
            for key in ["ijthsfwd", "ijthdfwd"] {
                need(mparams.insert(key.into(),limit).is_none(), || format!("{what}: duplicate {key} and ijth"))?;
            }
        }
        for (old, new) in [
            ("tox", "toxe"),
            ("nch", "ndep"),
            ("npeak", "ndep"),
            ("nlx", "lpe0"),
            ("ckappa", "ckappas"),
            ("cj", "cjs"),
            ("cjsw", "cjsws"),
            ("cjswg", "cjswgs"),
            ("js", "jss"),
            ("jsw", "jsws"),
            ("nj", "njs"),
            ("xti", "xtis"),
            ("pb", "pbs"),
            ("pbsw", "pbsws"),
            ("pbswg", "pbswgs"),
            ("mj", "mjs"),
            ("mjsw", "mjsws"),
            ("mjswg", "mjswgs"),
            ("nqsmod", "trnqsmod"),
        ] {
            if let Some(value) = mparams.remove(old) {
                need(mparams.insert(new.into(), value).is_none(), || {
                    format!("{what}: duplicate {old}")
                })?;
            }
        }
        let noise = mparams.remove("noimod").unwrap_or(1.0);
        let last = if revision == 330 { 6. } else { 4. };
        // An unknown selector matters only to a noise analysis.
        let known = noise.fract() == 0. && (1.0..=last).contains(&noise);
        let noise = if known { noise } else { 0. };
        let cap = match mparams.remove("capmod").unwrap_or(3.0) {
            0.0 => 0.0,
            1.0 | 2.0 => 1.0,
            3.0 => 2.0,
            v => return Err(format!("{what}: unsupported BSIM3 capmod={v}")),
        };
        let mob = match mparams.remove("mobmod").unwrap_or(1.0) {
            1.0 => 0.0,
            2.0 => 2.0,
            3.0 => 1.0,
            v => return Err(format!("{what}: unsupported BSIM3 mobmod={v}")),
        };
        for (key, value) in [
            ("toxe", 15e-9),
            ("permod", 0.0),
            ("ua", 2.25e-9),
            ("ua1", 4.31e-9),
            ("ub", 5.87e-19),
            ("ub1", -7.61e-18),
            ("prwg", 0.0),
            ("rdsw", 0.0),
            ("mobmod", mob),
            ("capmod", cap),
            (
                "fnoimod",
                if matches!(noise, 2.0 | 3.0 | 6.0) { 1.0 } else { 0.0 },
            ),
            ("noia", if nmos { 1e20 } else { 9.9e18 }),
            ("noib", if nmos { 5e4 } else { 2.4e3 }),
            ("noic", if nmos { -1.4e-12 } else { 1.4e-12 }),
        ] {
            mparams.entry(key.into()).or_insert(value);
        }
        Some(noise as u8)
    } else {
        None
    };
    let mp = Pm::parse(&mparams, MODEL_TABLE, &[], &format!("{label} model"))?;
    let mut card = d.params.clone();
    if let Some(value) = card.remove("nqsmod").filter(|_| legacy) {
        // BSIM3 has its own name for the selector.
        card.insert("trnqsmod".into(), value);
    }
    let ip = Pm::parse(&card, INST_TABLE, &[], label)?;
    let ty = if nmos { 1.0 } else { -1.0 };
    if let Some(v) = mp.get("version") {
        need((4.0..5.0).contains(&v), || {
            format!("{what}: BSIM4 model version {v} is not supported (4.x only)")
        })?;
    }
    let mobmod0 = {
        let v = mp.get("mobmod").unwrap_or(0.0);
        need(v.fract() == 0.0 && (0.0..=6.0).contains(&v), || {
            format!("{what}: mobMod = {v} is outside the supported range 0..=6")
        })?;
        v as i64
    };
    let mut r = Raw {
        m: &mp,
        ty,
        mobmod: mobmod0,
        tnom_c,
        ov: Default::default(),
    };
    let capmod = sel(&r, "capmod", 0, 2, what)?;
    let cvchargemod = sel(&r, "cvchargemod", 0, 1, what)?;
    let diomod = sel(&r, "diomod", 0, 2, what)?;
    let rdsmod = sel(&r, "rdsmod", 0, 1, what)?;
    let rbodymod_m = sel(&r, "rbodymod", 0, 2, what)?;
    let rgatemod_m = sel(&r, "rgatemod", 0, 3, what)?;
    let permod = sel(&r, "permod", 0, 1, what)?;
    let geomod_m = sel(&r, "geomod", 0, 10, what)?;
    let fnoimod = sel(&r, "fnoimod", 0, 1, what)?;
    let tnoimod = sel(&r, "tnoimod", 0, 2, what)?;
    let trnqs_m = sel(&r, "trnqsmod", 0, 1, what)?;
    let acnqs_m = sel(&r, "acnqsmod", 0, 1, what)?;
    let mtrlmod = sel(&r, "mtrlmod", 0, 1, what)?;
    let igcmod = sel(&r, "igcmod", 0, 2, what)?;
    let igbmod = sel(&r, "igbmod", 0, 1, what)?;
    let tempmod = sel(&r, "tempmod", 0, 3, what)?;
    let gidlmod = sel(&r, "gidlmod", 0, 1, what)?;
    let wpemod = sel(&r, "wpemod", 0, 1, what)?;
    let binunit = r.get("binunit");
    need(mtrlmod == 0, || {
        format!("{what}: mtrlMod = 1 (new material model) is not supported")
    })?;
    let inst_sel = |n: &str, model: i64, lo: i64, hi: i64| -> Result<i64, String> {
        match ip.get(n) {
            None => Ok(model),
            Some(v) => {
                need(v.fract() == 0.0 && v >= lo as f64 && v <= hi as f64, || {
                    format!("{what}: instance {n} = {v} is outside the supported range {lo}..={hi}")
                })?;
                Ok(v as i64)
            }
        }
    };
    let rbodymod = inst_sel("rbodymod", rbodymod_m, 0, 2)?;
    let rgatemod = inst_sel("rgatemod", rgatemod_m, 0, 3)?;
    let geomod = inst_sel("geomod", geomod_m, 0, 10)?;
    let rgeomod = inst_sel("rgeomod", 0, 0, 8)?;
    let trnqs = inst_sel("trnqsmod", trnqs_m, 0, 1)?;
    let acnqs = inst_sel("acnqsmod", acnqs_m, 0, 1)?;
    // ---- instance parameters
    let l = ip.or("l", 5.0e-6);
    let w = ip.or("w", 5.0e-6);
    let m = ip.or("m", 1.0);
    let nf = ip.or("nf", 1.0);
    let mult_i = ip.or("mult_i", 1.0);
    let mult_q = ip.or("mult_q", 1.0);
    let mult_fn = ip.or("mult_fn", 1.0);
    need(l > 0.0 && w > 0.0 && m > 0.0, || {
        format!("{what}: l, w and m must be positive")
    })?;
    need(nf >= 1.0 && nf.fract() == 0.0, || {
        format!("{what}: nf must be a positive integer")
    })?;
    let min_sd = ip.get("min").unwrap_or(0.0) as i64;
    let delvto = ip.or("delvto", 0.0);
    let mulu0 = ip.or("mulu0", 1.0);
    let sa = ip.or("sa", 0.0);
    let sb = ip.or("sb", 0.0);
    let dmcg_m = r.get("dmcg");
    let sd = ip.or("sd", 2.0 * dmcg_m);
    let mut sca = ip.or("sca", 0.0);
    let mut scb = ip.or("scb", 0.0);
    let mut scc = ip.or("scc", 0.0);
    let mut sc = ip.or("sc", 0.0);
    let xgw = ip.or("xgw", r.get("xgw"));
    let ngcon = ip.or("ngcon", r.get("ngcon"));
    let nrd = ip.or("nrd", 1.0);
    let nrs = ip.or("nrs", 1.0);
    let noise_an = ip.has("$noise");

    // ---- temperatures
    let tnom = r.get("tnom") + CTOK;
    let temp = temp_c + CTOK;
    need(tnom > 1.0 && tnom < 1e4 && temp > 1.0 && temp < 1e4, || {
        format!("{what}: temperature out of range")
    })?;
    let tratio = temp / tnom;
    let del_temp = temp - tnom;
    let vtm0 = KBOQ * tnom;
    let vtm = KBOQ * temp;

    // ---- oxide thickness bookkeeping (mtrlMod = 0)
    let dtox = r.get("dtox");
    let (mut toxe, mut toxp, mut toxm) = (r.get("toxe"), r.get("toxp"), r.get("toxm"));
    {
        let chktol = toxe.abs().max(toxp.abs()).max(dtox.abs()) * 1e-14;
        if mp.has("toxe")
            && mp.has("toxp")
            && mp.has("dtox")
            && (toxe - (toxp + dtox)).abs() > chktol
        {
            // all three given and inconsistent: dtox is ignored
        } else if mp.has("toxe") && !mp.has("toxp") {
            toxp = toxe - dtox;
        } else if !mp.has("toxe") && mp.has("toxp") {
            toxe = toxp + dtox;
            if !mp.has("toxm") {
                toxm = toxe;
            }
        }
    }
    need(toxe > 0.0 && toxp > 0.0 && toxm > 0.0, || {
        format!("{what}: oxide thickness must be positive")
    })?;
    r.ov.insert("toxe", toxe);
    r.ov.insert("toxp", toxp);
    r.ov.insert("toxm", toxm);
    let epsrox = r.get("epsrox");
    let epssub = EPSSI;
    let oxide_permittivity = if legacy { 3.453133e-11 } else { epsrox * EPS0 };
    let cf_m = if mp.has("cf") {
        r.get("cf")
    } else {
        2.0 * oxide_permittivity / PI * (1.0 + 0.4e-6 / toxe).ln()
    };
    r.ov.insert("cf", cf_m);
    let coxe = oxide_permittivity / toxe;
    let coxp = oxide_permittivity / toxp;
    let dlc_m = r.get("dlc");
    let dwc_m = r.get("dwc");
    let xj_m = r.get("xj");
    let cgdo_m = if mp.has("cgdo") {
        r.get("cgdo")
    } else if mp.has("dlc") && dlc_m > 0.0 {
        dlc_m * coxe - r.get("cgdl")
    } else {
        0.6 * xj_m * coxe
    };
    let cgso_m = if mp.has("cgso") {
        r.get("cgso")
    } else if mp.has("dlc") && dlc_m > 0.0 {
        dlc_m * coxe - r.get("cgsl")
    } else {
        0.6 * xj_m * coxe
    };
    let cgbo_m = if mp.has("cgbo") {
        r.get("cgbo")
    } else {
        2.0 * dwc_m * coxe
    };
    let factor1 = (epssub / oxide_permittivity * toxe).sqrt();
    let eg0 = 1.16 - 7.02e-4 * tnom * tnom / (tnom + 1108.0);
    let ni = 1.45e10
        * (tnom / 300.15)
        * (tnom / 300.15).sqrt()
        * (21.5565981 - eg0 / (2.0 * vtm0)).exp();
    let eg = 1.16 - 7.02e-4 * temp * temp / (temp + 1108.0);

    // ---- junction model values
    let clampv = |n: &str| r.get(n).max(0.1);
    let pbs = clampv("pbs");
    let pbsws = clampv("pbsws");
    let pbswgs = clampv("pbswgs");
    let pbd = clampv("pbd");
    let pbswd = clampv("pbswd");
    let pbswgd = clampv("pbswgd");
    let njs = r.get("njs");
    let njd = r.get("njd");
    let (t3s, t3d) = if temp != tnom {
        let t0 = eg0 / vtm0 - eg / vtm;
        let t1 = (temp / tnom).ln();
        (
            ((t0 + r.get("xtis") * t1) / njs).exp(),
            ((t0 + r.get("xtid") * t1) / njd).exp(),
        )
    } else {
        (1.0, 1.0)
    };
    let nonneg = |x: f64| x.max(0.0);
    let jss = nonneg(r.get("jss") * t3s);
    let jsws = nonneg(r.get("jsws") * t3s);
    let jswgs = nonneg(r.get("jswgs") * t3s);
    let jsd = nonneg(r.get("jsd") * t3d);
    let jswd = nonneg(r.get("jswd") * t3d);
    let jswgd = nonneg(r.get("jswgd") * t3d);
    let tcap = |cz: f64, tc: f64| -> f64 {
        let t0 = tc * del_temp;
        if t0 >= -1.0 {
            cz * (1.0 + t0)
        } else {
            0.0
        }
    };
    let cjsws0 = r.get("cjsws").max(0.0);
    let cjswd0 = r.get("cjswd").max(0.0);
    let cap_s = [
        tcap(r.get("cjs"), r.get("tcj")),
        tcap(cjsws0, r.get("tcjsw")),
        tcap(r.get("cjswgs"), r.get("tcjswg")),
    ];
    let cap_d = [
        tcap(r.get("cjd"), r.get("tcj")),
        tcap(cjswd0, r.get("tcjsw")),
        tcap(r.get("cjswgd"), r.get("tcjswg")),
    ];
    let phi_clamp = |p: f64, t: f64| (p - t * del_temp).max(0.01);
    let sjct_phi = [
        phi_clamp(pbs, r.get("tpb")),
        phi_clamp(pbsws, r.get("tpbsw")),
        phi_clamp(pbswgs, r.get("tpbswg")),
    ];
    let djct_phi = [
        phi_clamp(pbd, r.get("tpb")),
        phi_clamp(pbswd, r.get("tpbsw")),
        phi_clamp(pbswgd, r.get("tpbswg")),
    ];
    let sjct_mj = [r.get("mjs"), r.get("mjsws"), r.get("mjswgs")];
    let djct_mj = [r.get("mjd"), r.get("mjswd"), r.get("mjswgd")];
    let ijthdfwd = r.get("ijthdfwd").max(0.0);
    let ijthsfwd = r.get("ijthsfwd").max(0.0);
    let ijthdrev = r.get("ijthdrev").max(0.0);
    let ijthsrev = r.get("ijthsrev").max(0.0);
    let mut xjbvd = r.get("xjbvd");
    let mut xjbvs = r.get("xjbvs");
    if (xjbvd <= 0.0 && diomod == 2) || (xjbvd < 0.0 && diomod == 0) {
        xjbvd = 0.0;
    }
    if (xjbvs <= 0.0 && diomod == 2) || (xjbvs < 0.0 && diomod == 0) {
        xjbvs = 0.0;
    }
    let bvd = r.get("bvd").max(0.0);
    let bvs = r.get("bvs").max(0.0);

    // ---- sizes
    let ldrn = l;
    let wdrn = w / nf;
    let lnew = l + r.get("xl");
    let wnew = w / nf + r.get("xw");
    need(lnew > 0.0 && wnew > 0.0, || {
        format!("{what}: drawn size is not positive")
    })?;
    let mut s = Sz::default();
    {
        let t0 = lnew.powf(r.get("lln"));
        let t1 = wnew.powf(r.get("lwn"));
        let tmp1 = r.get("ll") / t0 + r.get("lw") / t1 + r.get("lwl") / (t0 * t1);
        s.dl = r.get("lint") + tmp1;
        let tmp2 = r.get("llc") / t0 + r.get("lwc") / t1 + r.get("lwlc") / (t0 * t1);
        s.dlc = dlc_m + tmp2;
        let t2 = lnew.powf(r.get("wln"));
        let t3 = wnew.powf(r.get("wwn"));
        let tmp1 = r.get("wl") / t2 + r.get("ww") / t3 + r.get("wwl") / (t2 * t3);
        s.dw = r.get("wint") + tmp1;
        let tmp2 = r.get("wlc") / t2 + r.get("wwc") / t3 + r.get("wwlc") / (t2 * t3);
        s.dwc = dwc_m + tmp2;
        s.dwj = r.get("dwj") + tmp2;
    }
    s.leff = lnew - 2.0 * s.dl;
    need(s.leff > 0.0, || {
        format!("{what}: effective channel length <= 0")
    })?;
    s.weff = wnew - 2.0 * s.dw;
    need(s.weff > 0.0, || {
        format!("{what}: effective channel width <= 0")
    })?;
    s.leffcv = lnew - 2.0 * s.dlc;
    need(s.leffcv > 0.0, || {
        format!("{what}: effective channel length for C-V <= 0")
    })?;
    s.weffcv = wnew - 2.0 * s.dwc;
    need(s.weffcv > 0.0, || {
        format!("{what}: effective channel width for C-V <= 0")
    })?;
    s.weffcj = wnew - 2.0 * s.dwj;
    need(s.weffcj > 0.0, || {
        format!("{what}: effective channel width for S/D junctions <= 0")
    })?;
    let (il, iw, ilw) = if binunit == 1.0 {
        (
            1.0e-6 / s.leff,
            1.0e-6 / s.weff,
            1.0e-12 / (s.leff * s.weff),
        )
    } else {
        (1.0 / s.leff, 1.0 / s.weff, 1.0 / (s.leff * s.weff))
    };
    bin_all(&r, il, iw, ilw, &mut s);
    s.aigs = r.bin_sd("aig", 's', il, iw, ilw);
    s.aigd = r.bin_sd("aig", 'd', il, iw, ilw);
    s.bigs = r.bin_sd("big", 's', il, iw, ilw);
    s.bigd = r.bin_sd("big", 'd', il, iw, ilw);
    s.cigs = r.bin_sd("cig", 's', il, iw, ilw);
    s.cigd = r.bin_sd("cig", 'd', il, iw, ilw);

    s.abulkcvfactor = 1.0 + (s.clc / s.leffcv).powf(s.cle);
    let t0 = tratio - 1.0;
    let pow_weff_wr = (s.weffcj * 1.0e6).powf(s.wr) * nf;
    s.ucs *= tratio.powf(s.ucste);
    let (mut t1, mut t2, mut t3, mut t4) = (0.0, 0.0, 0.0, 0.0);
    let rdswmin_m = r.get("rdswmin");
    let rdwmin_m = r.get("rdwmin");
    let rswmin_m = r.get("rswmin");
    if tempmod == 0 {
        s.ua += s.ua1 * t0;
        s.ub += s.ub1 * t0;
        s.uc += s.uc1 * t0;
        s.ud += s.ud1 * t0;
        s.vsattemp = s.vsat - s.at * t0;
        let t10 = s.prt * t0;
        if rdsmod != 0 {
            t1 = s.rdw + t10;
            t2 = rdwmin_m + t10;
            t3 = s.rsw + t10;
            t4 = rswmin_m + t10;
        }
        s.rds0 = (s.rdsw + t10) * nf / pow_weff_wr;
        s.rdswmin = (rdswmin_m + t10) * nf / pow_weff_wr;
    } else {
        if tempmod == 3 {
            s.ua *= tratio.powf(s.ua1);
            s.ub *= tratio.powf(s.ub1);
            s.uc *= tratio.powf(s.uc1);
            s.ud *= tratio.powf(s.ud1);
        } else {
            s.ua *= 1.0 + s.ua1 * del_temp;
            s.ub *= 1.0 + s.ub1 * del_temp;
            s.uc *= 1.0 + s.uc1 * del_temp;
            s.ud *= 1.0 + s.ud1 * del_temp;
        }
        s.vsattemp = s.vsat * (1.0 - s.at * del_temp);
        let t10 = 1.0 + s.prt * del_temp;
        if rdsmod != 0 {
            t1 = s.rdw * t10;
            t2 = rdwmin_m * t10;
            t3 = s.rsw * t10;
            t4 = rswmin_m * t10;
        }
        s.rds0 = s.rdsw * t10 * nf / pow_weff_wr;
        s.rdswmin = rdswmin_m * t10 * nf / pow_weff_wr;
    }
    s.rd0 = t1.max(0.0) / pow_weff_wr;
    s.rdwmin = t2.max(0.0) / pow_weff_wr;
    s.rs0 = t3.max(0.0) / pow_weff_wr;
    s.rswmin = t4.max(0.0) / pow_weff_wr;
    if s.u0 > 1.0 {
        s.u0 /= 1.0e4;
    }
    let t5 = 1.0 - s.up * (-s.leff / s.lp).exp();
    s.u0temp = s.u0 * t5 * tratio.powf(s.ute);
    s.eu = s.eu.max(0.0);
    s.ucs = s.ucs.max(0.0);
    s.vfbsdoff *= 1.0 + s.tvfbsdoff * del_temp;
    s.voff *= 1.0 + s.tvoff * del_temp;
    s.nfactor += s.tnfactor * del_temp / tnom;
    s.voffcv *= 1.0 + s.tvoffcv * del_temp;
    s.eta0 += s.teta0 * del_temp / tnom;
    let vtl_given = mp.has("vtl") && r.get("vtl") > 0.0;
    if vtl_given {
        s.lc = r.get("lc").max(0.0);
        let t0 = s.leff / (s.xn * s.leff + s.lc);
        s.tfactor = (1.0 - t0) / (1.0 + t0);
    }
    s.cgdo = (cgdo_m + s.cf) * s.weffcv;
    s.cgso = (cgso_m + s.cf) * s.weffcv;
    s.cgbo = cgbo_m * s.leffcv * nf;
    if !mp.has("ndep") && mp.has("gamma1") {
        let t0 = s.gamma1 * coxe;
        s.ndep = 3.01248e22 * t0 * t0;
    }
    s.phi = if legacy {
        2.0 * vtm0 * (s.ndep / ni).ln()
    } else {
        vtm0 * (s.ndep / ni).ln() + s.phin + 0.4
    };
    need(s.phi > 0.0, || {
        format!(
            "{what}: phi = {} is not positive (check phin and ndep)",
            s.phi
        )
    })?;
    s.sqrtphi = s.phi.sqrt();
    s.xdep0 = (2.0 * epssub / (Q_CH * s.ndep * 1.0e6)).sqrt() * s.sqrtphi;
    s.sqrtxdep0 = s.xdep0.sqrt();
    s.litl = (3.0 * 3.9 / epsrox * s.xj * toxe).sqrt();
    s.vbi = vtm0 * (s.nsd * s.ndep / (ni * ni)).ln();
    s.vfbsd = if s.ngate > 0.0 {
        vtm0 * (s.ngate / s.nsd).ln()
    } else {
        0.0
    };
    s.cdep0 = (Q_CH * epssub * s.ndep * 1.0e6 / 2.0 / s.phi).sqrt();
    let toxref = r.get("toxref");
    s.toxratio = (s.ntox * (toxref / toxe).ln()).exp() / toxe / toxe;
    s.toxratioedge =
        (s.ntox * (toxref / (toxe * s.poxedge)).ln()).exp() / toxe / toxe / s.poxedge / s.poxedge;
    let aechvb = if nmos { 4.97232e-7 } else { 3.42537e-7 };
    let bechvb = if nmos { 7.45669e11 } else { 1.16645e12 };
    let dlcig = r.get("dlcig").max(0.0);
    let dlcigd = r.get("dlcigd").max(0.0);
    s.aechvbedges = aechvb * s.weff * dlcig * s.toxratioedge;
    s.aechvbedged = aechvb * s.weff * dlcigd * s.toxratioedge;
    s.bechvbedge = -bechvb * toxe * s.poxedge;
    s.aechvb = aechvb * s.weff * s.leff * s.toxratio;
    s.bechvb = -bechvb * toxe;
    s.mstar = 0.5 + s.minv.atan() / PI;
    s.mstarcv = 0.5 + s.minvcv.atan() / PI;
    s.voffcbn = s.voff + r.get("voffl") / s.leff;
    s.voffcbncv = s.voffcv + r.get("voffcvl") / s.leff;
    s.ldeb = (epssub * vtm0 / (Q_CH * s.ndep * 1.0e6)).sqrt() / 3.0;
    s.acde *= (s.ndep / 2.0e16).powf(-0.25);
    if mp.has("k1") || mp.has("k2") {
        if !mp.has("k1") {
            s.k1 = 0.53;
        }
        if !mp.has("k2") {
            s.k2 = -0.0186;
        }
    } else {
        if !mp.has("vbx") {
            s.vbx = s.phi - 7.7348e-4 * s.ndep * s.xt * s.xt;
        }
        if s.vbx > 0.0 {
            s.vbx = -s.vbx;
        }
        if s.vbm > 0.0 {
            s.vbm = -s.vbm;
        }
        if !mp.has("gamma1") {
            s.gamma1 = 5.753e-12 * s.ndep.sqrt() / coxe;
        }
        if !mp.has("gamma2") {
            s.gamma2 = 5.753e-12 * s.nsub.sqrt() / coxe;
        }
        let t0 = s.gamma1 - s.gamma2;
        let t1 = (s.phi - s.vbx).sqrt() - s.sqrtphi;
        let t2 = (s.phi * (s.phi - s.vbm)).sqrt() - s.phi;
        s.k2 = t0 * t1 / (2.0 * t2 + s.vbm);
        s.k1 = s.gamma2 - 2.0 * s.k2 * (s.phi - s.vbm).sqrt();
    }
    if !mp.has("vfb") {
        s.vfb = if mp.has("vth0") {
            ty * s.vth0 - s.phi - s.k1 * s.sqrtphi
        } else {
            -1.0
        };
    }
    if !mp.has("vth0") {
        s.vth0 = ty * (s.vfb + s.phi + s.k1 * s.sqrtphi);
    }
    s.k1ox = s.k1 * toxe / toxm;
    let tmp = (epssub / oxide_permittivity * toxe * s.xdep0).sqrt();
    let theta_f = |x: f64| {
        if legacy {
            let a = (-0.5 * x).exp().max(MIN_EXP);
            a * (1.0 + 2.0 * a)
        } else {
            theta_f(x)
        }
    };
    s.theta0vb0 = theta_f(s.dsub * s.leff / tmp);
    s.thetarout = s.pdibl1 * theta_f(s.drout * s.leff / tmp) + s.pdibl2;
    {
        let tmp = s.xdep0.sqrt();
        let tmp1 = s.vbi - s.phi;
        let tmp2 = factor1 * tmp;
        let t8 = s.dvt0w * theta_f(s.dvt1w * s.weff * s.leff / tmp2) * tmp1;
        let t9 = s.dvt0 * theta_f(s.dvt1 * s.leff / tmp2) * tmp1;
        let t4 = toxe * s.phi / (s.weff + s.w0);
        let t0 = (1.0 + s.lpe0 / s.leff).sqrt();
        let t3 = if tempmod <= 1 {
            (s.kt1 + s.kt1l / s.leff) * (tratio - 1.0)
        } else {
            -s.kt1 * (tratio - 1.0)
        };
        let t5 = s.k1ox * (t0 - 1.0) * s.sqrtphi + t3;
        s.vfbzbfactor = -t8 - t9 + s.k3 * t4 + t5 - s.phi - s.k1 * s.sqrtphi;
    }
    // length of diffusion (stress) quantities
    let wlod = r.get("wlod").max(0.0);
    let w_tmp = wnew + wlod;
    {
        let t0 = lnew.powf(r.get("llodku0"));
        let t1 = w_tmp.powf(r.get("wlodku0"));
        s.ku0 = 1.0 + (r.get("lku0") / t0 + r.get("wku0") / t1 + r.get("pku0") / (t0 * t1));
        let t0 = lnew.powf(r.get("llodvth"));
        let t1 = w_tmp.powf(r.get("wlodvth"));
        s.kvth0 = 1.0 + (r.get("lkvth0") / t0 + r.get("wkvth0") / t1 + r.get("pkvth0") / (t0 * t1));
        s.kvth0 = (s.kvth0 * s.kvth0 + 1.0e-9).sqrt();
        s.ku0temp = s.ku0 * (1.0 + r.get("tku0") * (tratio - 1.0)) + 1.0e-9;
        let inv_saref = 1.0 / (r.get("saref") + 0.5 * ldrn);
        let inv_sbref = 1.0 / (r.get("sbref") + 0.5 * ldrn);
        s.inv_od_ref = inv_saref + inv_sbref;
        s.rho_ref = r.get("ku0") / s.ku0temp * s.inv_od_ref;
    }
    if mobmod0 == 3 {
        let lt1 = factor1 * s.sqrtxdep0;
        let theta0 = theta_f(s.dvt1 * s.leff / lt1);
        let tmp1 = epssub / s.xdep0;
        let tmp2 = s.nfactor * tmp1;
        let tmp3 = (tmp2 + s.cdsc * theta0 + s.cit) / coxe;
        let n0 = if tmp3 >= -0.5 {
            1.0 + tmp3
        } else {
            (1.0 + 3.0 * tmp3) / (3.0 + 8.0 * tmp3)
        };
        let t0 = n0 * vtm;
        let t2 = s.voffcbn / t0;
        let t3 = if t2 < -EXP_THR {
            coxe * MIN_EXP / s.cdep0
        } else if t2 > EXP_THR {
            coxe * MAX_EXP / s.cdep0
        } else {
            t2.exp() * coxe / s.cdep0
        };
        let t4 = s.mstar + t3 * n0;
        s.vgsteffvth = t0 * 2.0f64.ln() / t4;
    }
    s.dvtp2factor = s.dvtp5 + s.dvtp2 * dexp_f(-s.dvtp3 * s.leff.ln());

    // ---- instance level threshold / mobility quantities
    let mut u0temp_i;
    let mut vth0_i;
    let vsattemp_i;
    let eta0_i;
    let mut k2_i;
    if sa > 0.0 && sb > 0.0 && (nf == 1.0 || (nf > 1.0 && sd > 0.0)) {
        need(nf <= 4096.0, || {
            format!("{what}: stress calculation exceeds 4096 fingers")
        })?;
        let kvsat = r.get("kvsat").clamp(-1.0, 1.0);
        let (mut inv_sa, mut inv_sb) = (0.0, 0.0);
        for i in 0..(nf as i64) {
            let fi = i as f64;
            inv_sa += 1.0 / nf / (sa + 0.5 * ldrn + fi * (sd + ldrn));
            inv_sb += 1.0 / nf / (sb + 0.5 * ldrn + fi * (sd + ldrn));
        }
        let inv_od_eff = inv_sa + inv_sb;
        let rho = r.get("ku0") / s.ku0temp * inv_od_eff;
        u0temp_i = s.u0temp * ((1.0 + rho) / (1.0 + s.rho_ref));
        vsattemp_i = s.vsattemp * ((1.0 + kvsat * rho) / (1.0 + kvsat * s.rho_ref));
        let od_offset = inv_od_eff - s.inv_od_ref;
        let dvth0_lod = r.get("kvth0") / s.kvth0 * od_offset;
        let dk2_lod = r.get("stk2") / s.kvth0.powf(r.get("lodk2")) * od_offset;
        let deta0_lod = r.get("steta0") / s.kvth0.powf(r.get("lodeta0")) * od_offset;
        vth0_i = s.vth0 + dvth0_lod;
        eta0_i = s.eta0 + deta0_lod;
        k2_i = s.k2 + dk2_lod;
    } else {
        u0temp_i = s.u0temp;
        vth0_i = s.vth0;
        vsattemp_i = s.vsattemp;
        eta0_i = s.eta0;
        k2_i = s.k2;
    }
    if wpemod != 0 {
        if !ip.has("sca") && !ip.has("scb") && !ip.has("scc") && ip.has("sc") && sc > 0.0 {
            let scref = r.get("scref");
            let t1 = sc + wdrn;
            let t2 = 1.0 / scref;
            sca = scref * scref / (sc * t1);
            scb = ((0.1 * sc + 0.01 * scref) * (-10.0 * sc * t2).exp()
                - (0.1 * t1 + 0.01 * scref) * (-10.0 * t1 * t2).exp())
                / wdrn;
            scc = ((0.05 * sc + 0.0025 * scref) * (-20.0 * sc * t2).exp()
                - (0.05 * t1 + 0.0025 * scref) * (-20.0 * t1 * t2).exp())
                / wdrn;
        }
        sca = sca.max(0.0);
        scb = scb.max(0.0);
        scc = scc.max(0.0);
        sc = sc.max(0.0);
        let sceff = sca + r.get("web") * scb + r.get("wec") * scc;
        vth0_i += s.kvth0we * sceff;
        k2_i += s.k2we * sceff;
        let t3 = (1.0 + s.ku0we * sceff).max(0.0);
        u0temp_i *= t3;
    }
    let _ = (sc, sca, scb, scc);
    vth0_i += delvto;
    let vfb_i = s.vfb + ty * delvto;
    u0temp_i *= mulu0;
    {
        let t3 = ty * vth0_i - vfb_i - s.phi;
        let t4 = t3 + t3;
        let t5 = 2.5 * t3;
        s.u0temp = u0temp_i;
        let vtfbphi1 = (if nmos { t4 } else { t5 }).max(0.0);
        let vtfbphi2 = (4.0 * t3).max(0.0);
        let mut vbsc = if k2_i < 0.0 {
            let t0 = 0.5 * s.k1 / k2_i;
            (0.9 * (s.phi - t0 * t0)).clamp(-30.0, -3.0)
        } else {
            -30.0
        };
        if vbsc > s.vbm {
            vbsc = s.vbm;
        }
        let k2ox = k2_i * toxe / toxm;
        let vfbzb = s.vfbzbfactor + ty * vth0_i;

        // ---- body / gate resistances
        let lnl = (s.leff * 1.0e6).ln();
        let lnw = (s.weff * 1.0e6).ln();
        let lnnf = nf.ln();
        let mut bodymode: i64 = 5;
        if !mp.has("rbps0") || !mp.has("rbpd0") {
            bodymode = 1;
        } else if (!mp.has("rbsbx0") && !mp.has("rbsby0"))
            || (!mp.has("rbdbx0") && !mp.has("rbdby0"))
        {
            bodymode = 3;
        }
        let gbmin = r.get("gbmin");
        let (mut rbdb, mut rbsb, mut rbpb, mut rbps, mut rbpd) = (
            ip.or("rbdb", r.get("rbdb")),
            ip.or("rbsb", r.get("rbsb")),
            ip.or("rbpb", r.get("rbpb")),
            ip.or("rbps", r.get("rbps")),
            ip.or("rbpd", r.get("rbpd")),
        );
        if rbodymod == 2 {
            let e = |a: &str, b: &str, c: &str, base: &str| {
                r.get(base) * (r.get(a) * lnl + r.get(b) * lnw + r.get(c) * lnnf).exp()
            };
            if bodymode == 5 {
                let rbsbx = e("rbsdbxl", "rbsdbxw", "rbsdbxnf", "rbsbx0");
                let rbsby = e("rbsdbyl", "rbsdbyw", "rbsdbynf", "rbsby0");
                rbsb = rbsbx * rbsby / (rbsbx + rbsby);
                let rbdbx = e("rbsdbxl", "rbsdbxw", "rbsdbxnf", "rbdbx0");
                let rbdby = e("rbsdbyl", "rbsdbyw", "rbsdbynf", "rbdby0");
                rbdb = rbdbx * rbdby / (rbdbx + rbdby);
            }
            if bodymode == 3 || bodymode == 5 {
                rbps = e("rbpsl", "rbpsw", "rbpsnf", "rbps0");
                rbpd = e("rbpdl", "rbpdw", "rbpdnf", "rbpd0");
            }
            let rbpbx = e("rbpbxl", "rbpbxw", "rbpbxnf", "rbpbx0");
            let rbpby = e("rbpbyl", "rbpbyw", "rbpbynf", "rbpby0");
            rbpb = rbpbx * rbpby / (rbpbx + rbpby);
        }
        let gsel = |rv: f64| if rv < 1.0e-3 { 1.0e3 } else { gbmin + 1.0 / rv };
        let (mut grbdb, mut grbpb, mut grbps, mut grbsb, mut grbpd) = (0.0, 0.0, 0.0, 0.0, 0.0);
        if rbodymod == 1 || (rbodymod == 2 && bodymode == 5) {
            grbdb = gsel(rbdb);
            grbpb = gsel(rbpb);
            grbps = gsel(rbps);
            grbsb = gsel(rbsb);
            grbpd = gsel(rbpd);
        }
        if rbodymod == 2 && bodymode == 3 {
            grbdb = gbmin;
            grbsb = gbmin;
            grbpb = gsel(rbpb);
            grbps = gsel(rbps);
            grbpd = gsel(rbpd);
        }
        if rbodymod == 2 && bodymode == 1 {
            grbdb = gbmin;
            grbsb = gbmin;
            grbps = 1.0e3;
            grbpd = 1.0e3;
            grbpb = gsel(rbpb);
        }
        let rshg = r.get("rshg");
        let mut grgeltd =
            rshg * (xgw + s.weffcj / 3.0 / ngcon) / (ngcon * nf * (lnew - r.get("xgl")));
        if grgeltd > 0.0 {
            grgeltd = 1.0 / grgeltd;
        } else {
            grgeltd = 1.0e3;
        }

        // ---- diffusion geometry
        let dmcg = dmcg_m - r.get("dmcgt");
        let dmci = r.get("dmci");
        let dmdg = r.get("dmdg") - r.get("dmcgt");
        let wcj = s.weffcj;
        let geo = |_k: i64| pa_geo(nf, geomod, min_sd, wcj, dmcg, dmci, dmdg);
        // Only BSIM4 infers an isolated-edge perimeter from finger width.
        let (pseff_g, pdeff_g, aseff_g, adeff_g) =
            if legacy { (0., 0., 0., 0.) } else { geo(0) };
        let psc = |given: bool, v: f64, geo_v: f64| -> f64 {
            let x = if given {
                if v <= 0.0 {
                    0.0
                } else if permod == 0 {
                    v
                } else {
                    v - wcj * nf
                }
            } else {
                geo_v
            };
            x.max(0.0)
        };
        let pseff = psc(ip.has("ps"), ip.or("ps", 0.0), pseff_g);
        let pdeff = psc(ip.has("pd"), ip.or("pd", 0.0), pdeff_g);
        let aseff = if ip.has("as") {
            ip.or("as", 0.0)
        } else {
            aseff_g
        }
        .max(0.0);
        let adeff = if ip.has("ad") {
            ip.or("ad", 0.0)
        } else {
            adeff_g
        }
        .max(0.0);
        let rsh = r.get("rsh");
        // S/D series resistance nodes (as created by the model setup)
        let create = |sq_given: bool, sq: f64, source: bool| -> bool {
            if rdsmod != 0 || (tnoimod == 1 && noise_an) {
                true
            } else if rsh > 0.0 {
                if sq_given && sq > 0.0 {
                    true
                } else if !sq_given && rgeomod != 0 {
                    rdseff_geo(
                        nf, geomod, rgeomod, min_sd, w, rsh, dmcg, dmci, dmdg, source,
                    ) > 0.0
                } else {
                    false
                }
            } else {
                false
            }
        };
        // BSIM3 ACM=0 assigns one square to each diffusion when the
        // instance omits NRD/NRS. BSIM4 instead uses its geometry flags.
        let has_dp = create(legacy || ip.has("nrd"), nrd, false);
        let has_sp = create(legacy || ip.has("nrs"), nrs, true);
        let cond = |has: bool, sq_given: bool, sq: f64, source: bool| -> f64 {
            if !has {
                return 0.0;
            }
            let rr = if sq_given {
                rsh * sq
            } else if rgeomod > 0 {
                rdseff_geo(
                    nf, geomod, rgeomod, min_sd, wcj, rsh, dmcg, dmci, dmdg, source,
                )
            } else {
                0.0
            };
            if rr > 0.0 {
                1.0 / rr
            } else {
                1.0e3
            }
        };
        let gspr = cond(has_sp, legacy || ip.has("nrs"), nrs, true);
        let gdpr = cond(has_dp, legacy || ip.has("nrd"), nrd, false);

        // ---- junction saturation currents and diode helpers
        let vtmj = |nj: f64| vtm * nj;
        let nvtms = vtmj(njs);
        let nvtmd = vtmj(njd);
        let source_sat = if aseff <= 0.0 && pseff <= 0.0 {
            if legacy { 1e-14 } else { 0. }
        } else {
            aseff * jss + pseff * jsws + if legacy { 0. } else { wcj * nf * jswgs }
        };
        let drain_sat = if adeff <= 0.0 && pdeff <= 0.0 {
            if legacy { 1e-14 } else { 0. }
        } else {
            adeff * jsd + pdeff * jswd + if legacy { 0. } else { wcj * nf * jswgd }
        };
        let (
            mut vjsm_fwd,
            mut ivjsm_fwd,
            mut sslp_fwd,
            mut vjsm_rev,
            mut ivjsm_rev,
            mut sslp_rev,
            mut xexpbvs,
        ) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        if source_sat > 0.0 {
            match diomod {
                0 => {
                    xexpbvs = if bvs / nvtms > EXP_THR {
                        xjbvs * MIN_EXP
                    } else {
                        xjbvs * (-bvs / nvtms).exp()
                    };
                }
                1 => {
                    vjsm_fwd = if legacy && ijthsfwd == 0. { f64::MAX } else { dio_vjm(nvtms, ijthsfwd, source_sat, 0.0) };
                    ivjsm_fwd = source_sat + ijthsfwd;
                }
                _ => {
                    xexpbvs = if bvs / nvtms > EXP_THR {
                        xjbvs * MIN_EXP
                    } else {
                        (-bvs / nvtms).exp() * xjbvs
                    };
                    vjsm_fwd = dio_vjm(nvtms, ijthsfwd, source_sat, xexpbvs);
                    let t0 = (vjsm_fwd / nvtms).exp();
                    ivjsm_fwd = source_sat * (t0 - xexpbvs / t0 + xexpbvs - 1.0);
                    sslp_fwd = source_sat * (t0 + xexpbvs / t0) / nvtms;
                    let mut t2 = ijthsrev / source_sat;
                    if t2 < 1.0 {
                        t2 = 10.0;
                    }
                    vjsm_rev = -bvs - nvtms * ((t2 - 1.0) / xjbvs).ln();
                    let t1 = xjbvs * (-(bvs + vjsm_rev) / nvtms).exp();
                    ivjsm_rev = source_sat * (1.0 + t1);
                    sslp_rev = -source_sat * t1 / nvtms;
                }
            }
        }
        let (
            mut vjdm_fwd,
            mut ivjdm_fwd,
            mut dslp_fwd,
            mut vjdm_rev,
            mut ivjdm_rev,
            mut dslp_rev,
            mut xexpbvd,
        ) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        if drain_sat > 0.0 {
            match diomod {
                0 => {
                    xexpbvd = if bvd / nvtmd > EXP_THR {
                        xjbvd * MIN_EXP
                    } else {
                        xjbvd * (-bvd / nvtmd).exp()
                    };
                }
                1 => {
                    vjdm_fwd = if legacy && ijthdfwd == 0. { f64::MAX } else { dio_vjm(nvtmd, ijthdfwd, drain_sat, 0.0) };
                    ivjdm_fwd = drain_sat + ijthdfwd;
                }
                _ => {
                    xexpbvd = if bvd / nvtmd > EXP_THR {
                        xjbvd * MIN_EXP
                    } else {
                        (-bvd / nvtmd).exp() * xjbvd
                    };
                    vjdm_fwd = dio_vjm(nvtmd, ijthdfwd, drain_sat, xexpbvd);
                    let t0 = (vjdm_fwd / nvtmd).exp();
                    ivjdm_fwd = drain_sat * (t0 - xexpbvd / t0 + xexpbvd - 1.0);
                    dslp_fwd = drain_sat * (t0 + xexpbvd / t0) / nvtmd;
                    let mut t2 = ijthdrev / drain_sat;
                    if t2 < 1.0 {
                        t2 = 10.0;
                    }
                    vjdm_rev = -bvd - nvtmd * ((t2 - 1.0) / xjbvd).ln();
                    let t1 = xjbvd * (-(bvd + vjdm_rev) / nvtmd).exp();
                    ivjdm_rev = drain_sat * (1.0 + t1);
                    dslp_rev = -drain_sat * t1 / nvtmd;
                }
            }
        }
        // tunnelling (TAT) reverse currents
        let t0 = tratio - 1.0;
        let njts_t = [
            r.get("njts") * (1.0 + r.get("tnjts") * t0),
            r.get("njtssw") * (1.0 + r.get("tnjtssw") * t0),
            r.get("njtsswg") * (1.0 + r.get("tnjtsswg") * t0),
            r.get("njtsd") * (1.0 + r.get("tnjtsd") * t0),
            r.get("njtsswd") * (1.0 + r.get("tnjtsswd") * t0),
            r.get("njtsswgd") * (1.0 + r.get("tnjtsswgd") * t0),
        ];
        let t7 = eg0 / vtm * t0;
        let e = |x: f64| dexp_f(x * t7);
        let jtweff = r.get("jtweff").max(0.0);
        let t11 = (jtweff / wcj).sqrt() + 1.0;
        let t10 = wcj * nf;
        let s_rev = [
            e(r.get("xtss")) * aseff * r.get("jtss"),
            e(r.get("xtssws")) * pseff * r.get("jtssws"),
            e(r.get("xtsswgs")) * t10 * t11 * r.get("jtsswgs"),
        ];
        let d_rev = [
            e(r.get("xtsd")) * adeff * r.get("jtsd"),
            e(r.get("xtsswd")) * pdeff * r.get("jtsswd"),
            e(r.get("xtsswgd")) * t10 * t11 * r.get("jtsswgd"),
        ];

        // ---- node map
        let mut ni_ = 0usize;
        let mut owner: Vec<usize> = vec![0, 1, 2, 3];
        let alloc = |own: usize, ni_: &mut usize, owner: &mut Vec<usize>| -> usize {
            let k = 4 + *ni_;
            *ni_ += 1;
            owner.push(own);
            k
        };
        let n_dp = if has_dp {
            alloc(0, &mut ni_, &mut owner)
        } else {
            0
        };
        let n_sp = if has_sp {
            alloc(2, &mut ni_, &mut owner)
        } else {
            2
        };
        let n_gp = if rgatemod > 0 {
            alloc(1, &mut ni_, &mut owner)
        } else {
            1
        };
        let n_gm = if rgatemod == 3 {
            alloc(1, &mut ni_, &mut owner)
        } else {
            1
        };
        let (n_db, n_bp, n_sb) = if rbodymod != 0 {
            let a = alloc(3, &mut ni_, &mut owner);
            let b = alloc(3, &mut ni_, &mut owner);
            let c = alloc(3, &mut ni_, &mut owner);
            (a, b, c)
        } else {
            (3, 3, 3)
        };
        let relaxation = if acnqs == 1 {
            let drain = alloc(0, &mut ni_, &mut owner);
            let source = alloc(2, &mut ni_, &mut owner);
            Some((drain, source, elm))
        } else { None };
        let deficit = (trnqs == 1).then(|| (alloc(1, &mut ni_, &mut owner), elm));
        if !legacy && (trnqs == 1 || acnqs == 1) {
            need(s.xrcrg1 > 0. && s.xrcrg2 > 0., || format!("{what}: NQS requires positive xrcrg1 and xrcrg2"))?;
        }
        need(4 + ni_ <= super::ND, || {
            format!("{what}: too many internal nodes")
        })?;

        let sjct_phi_ = sjct_phi;
        // BSIM3's perimeter includes the edge adjoining the gate. Its
        // leakage calculation uses the full perimeter, capacitance splits it.
        let diffusion_cap = |c: [f64; 3], area: f64, perimeter: f64| {
            let gate = wcj * nf;
            let (side, edge) = if legacy {
                ((perimeter - gate).max(0.0), gate.min(perimeter))
            } else {
                (perimeter, gate)
            };
            [c[0] * area, c[1] * side, c[2] * edge]
        };
        let b = Bsim4 {
            gmin: d.gmin/m,
            bsim3_noise,
            revision,
            ty,
            capmod,
            legacy_cv1,
            relaxation,
            deficit,
            cvchargemod,
            diomod,
            rdsmod,
            rbodymod,
            rgatemod,
            mobmod: mobmod0,
            igcmod,
            igbmod,
            gidlmod,
            tempmod,
            tnoimod,
            fnoimod,
            toxe,
            toxp,
            coxe,
            coxp,
            epssub,
            factor1,
            vtm,
            vtm0,
            temp,
            tnom,
            xpart: r.get("xpart"),
            idovvdsc: r.get("idovvdsc"),
            gidlclamp: r.get("gidlclamp"),
            lintnoi: r.get("lintnoi"),
            ntnoi: r.get("ntnoi"),
            rnoia: r.get("rnoia"),
            rnoib: r.get("rnoib"),
            tnoia: r.get("tnoia"),
            tnoib: r.get("tnoib"),
            rnoic: r.get("rnoic"),
            tnoic: r.get("tnoic"),
            em: r.get("em"),
            ef: r.get("ef"),
            af: r.get("af"),
            kf: r.get("kf"),
            noia: r.get("noia"),
            noib: r.get("noib"),
            noic: r.get("noic"),
            vtl_given,
            lambda_given: mp.has("lambda") && r.get("lambda") > 0.0,
            pigcd_given: mp.has("pigcd"),
            bdos: r.get("bdos"),
            ados: r.get("ados"),
            pditsl: r.get("pditsl"),
            nvtms,
            nvtmd,
            sjct_phi: sjct_phi_,
            djct_phi,
            sjct_mj,
            djct_mj,
            cap_s: diffusion_cap(cap_s, aseff, pseff),
            cap_d: diffusion_cap(cap_d, adeff, pdeff),
            bvs,
            bvd,
            xjbvs,
            xjbvd,
            vtss: r.get("vtss"),
            vtsd: r.get("vtsd"),
            vtssws: r.get("vtssws"),
            vtsswd: r.get("vtsswd"),
            vtsswgs: r.get("vtsswgs"),
            vtsswgd: r.get("vtsswgd"),
            njts_t,
            nf,
            m,
            mult_i,
            mult_q,
            mult_fn,
            p: s.clone(),
            vth0: vth0_i,
            vfb: vfb_i,
            eta0: eta0_i,
            k2ox,
            u0temp: u0temp_i,
            vsattemp: vsattemp_i,
            vtfbphi1,
            vtfbphi2,
            vbsc,
            vfbzb,
            source_sat,
            drain_sat,
            vjsm_fwd,
            ivjsm_fwd,
            sslp_fwd,
            vjsm_rev,
            ivjsm_rev,
            sslp_rev,
            xexpbvs,
            vjdm_fwd,
            ivjdm_fwd,
            dslp_fwd,
            vjdm_rev,
            ivjdm_rev,
            dslp_rev,
            xexpbvd,
            s_rev,
            d_rev,
            grgeltd,
            gdpr,
            gspr,
            grbdb,
            grbpb,
            grbps,
            grbsb,
            grbpd,
            bodymode,
            n_d: 0,
            n_g: 1,
            n_s: 2,
            n_b: 3,
            n_dp,
            n_sp,
            n_gp,
            n_gm,
            n_db,
            n_bp,
            n_sb,
        };
        need(b.vtm.is_finite() && b.p.u0temp.is_finite(), || {
            format!("{what}: parameters overflow")
        })?;
        let nint = ni_;
        Ok(Core {
            gmin:d.gmin,
            kind: Kind::Bsim4(Box::new(b)),
            nt: 4,
            ni: nint,
            owner,
            label: label.to_string(),
        })
    }
}

/// `exp(x)/(exp(x)-1)^2`-type threshold function of the short channel terms:
/// `exp(t)/((exp(t)-1)^2 + 2 exp(t) MIN_EXP)`, saturated beyond the exponent limit.
fn theta_f(t0: f64) -> f64 {
    if t0 < EXP_THR {
        let t1 = t0.exp();
        let t2 = t1 - 1.0;
        t1 / (t2 * t2 + 2.0 * t1 * MIN_EXP)
    } else {
        1.0 / (MAX_EXP - 2.0)
    }
}
