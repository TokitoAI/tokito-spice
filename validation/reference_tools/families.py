"""Authored, self-contained decks covering device families, source types and analyses.

Every deck is bounded (small node count, short .tran) and has no .control, includes, paths or plugins.
Decks are cross products of small benches x analyses so coverage gaps are visible by construction.
"""
import os

# ---- analysis cards per "output" bench style -------------------------------------------------
def acs(out, src, ins=None):
    return {
        "op": ".op",
        "ac_dec": ".ac dec 5 10 1meg",
        "ac_oct": ".ac oct 3 100 10k",
        "ac_lin": ".ac lin 11 1k 11k",
        "noise": ".noise v(%s) %s dec 4 10 1meg" % (out, src),
        "noise_summary": ".noise v(%s) %s dec 4 10 1meg 2" % (out, src),
        "tf": ".tf v(%s) %s" % (out, src),
        "pz_vol_pz": ".pz %s 0 %s 0 vol pz" % (ins or "in", out),
        "pz_cur_pol": ".pz %s 0 %s 0 cur pol" % (ins or "in", out),
        "sens_dc": ".sens v(%s)" % out,
        "sens_ac": ".sens v(%s) ac dec 3 100 100k" % out,
    }


def rc_bench(src_card):
    return ("RC bench\nV1 in 0 %s\nR1 in out 1k\nC1 out 0 100n\nRL out 0 10k\n" % src_card)


SRC_AC = "DC 1 AC 1"
WAVES = {
    "pulse": "PULSE(0 2 50u 10u 20u 100u 300u)",
    "sin": "SIN(0.5 1 5k 20u 1k 30)",
    "exp": "EXP(0 2 20u 50u 150u 100u)",
    "sffm": "SFFM(0.5 1 10k 2 2k)",
    "am": "AM(1 0.5 2k 20k 10u)",
    "pwl": "PWL(0 0 50u 2 150u 2 200u -1 300u 0)",
    "pwl_r": "PWL(0 0 50u 1 100u 0 r=0)",
}

DECKS = []   # (id, family tags, text)


def add(id_, fam, text):
    DECKS.append((id_, fam, text.strip("\n") + "\n"))


def build():
    DECKS.clear()
    # ------------------------------------------------------------ passives / RC bench x all analyses
    a = acs("out", "V1")
    for k in ("op", "ac_dec", "ac_oct", "ac_lin", "noise", "noise_summary", "tf", "pz_vol_pz", "pz_cur_pol", "sens_dc", "sens_ac"):
        add("rc_%s" % k, "rcl", rc_bench(SRC_AC) + a[k] + "\n.end")
    add("rc_dc_lin", "rcl", rc_bench("DC 0") + ".dc V1 0 5 0.5\n.end")
    add("negative_dc_dec_sweep_syntax", "negative", rc_bench("DC 1") + ".dc V1 dec 3 0.1 100\n.end")
    add("negative_dc_oct_sweep_syntax", "negative", rc_bench("DC 1") + ".dc V1 oct 2 0.25 8\n.end")
    add("rc_dc_neg_step", "rcl", rc_bench("DC 0") + ".dc V1 5 0 -1\n.end")
    add("rc_dc_nested", "rcl", "nested dc\nV1 in 0 0\nV2 b 0 0\nR1 in out 1k\nR2 b out 2k\nR3 out 0 3k\n.dc V1 0 2 1 V2 0 3 1\n.end")
    add("rc_dc_temp", "rcl", "temp sweep\nV1 in 0 1\nR1 in out 1k tc1=1e-3 tc2=1e-6\nR2 out 0 1k\n.dc temp -20 100 20\n.end")
    add("rc_dc_resistor_sweep", "rcl", "res sweep\nV1 in 0 1\nR1 in out 1k\nR2 out 0 1k\n.dc R2 500 2k 250\n.end")
    add("rc_dc_current_src", "rcl", "isrc sweep\nI1 0 n1 1m\nR1 n1 0 1k\nR2 n1 n2 2k\nR3 n2 0 1k\n.dc I1 0 5m 1m\n.end")
    add("rc_dc_two_src_swap", "rcl", "dc two sources voltage/current\nV1 a 0 0\nI2 0 b 0\nR1 a b 1k\nR2 b 0 1k\n.dc V1 0 4 2 I2 0 2m 1m\n.end")
    for w, card in WAVES.items():
        add("rc_tran_%s" % w, "rcl", rc_bench(card) + ".tran 2u 400u\n.end")
    add("rc_tran_uic_ic", "rcl", "uic\nV1 in 0 DC 0\nR1 in out 1k\nC1 out 0 1u IC=2\n.tran 20u 4m UIC\n.end")
    add("rc_tran_ic_card", "rcl", "ic card\nR1 out 0 1k\nC1 out 0 1u\n.ic V(out)=3\n.tran 20u 4m UIC\n.end")
    add("rc_tran_tmax", "rcl", rc_bench(WAVES["pulse"]) + ".tran 5u 400u 100u 1u\n.end")
    add("rc_tran_tstart", "rcl", rc_bench(WAVES["sin"]) + ".tran 5u 600u 200u\n.end")
    add("rc_tran_gear", "rcl", rc_bench(WAVES["pulse"]) + ".options method=gear\n.tran 2u 400u\n.end")
    add("rc_tran_trap_tight", "rcl", rc_bench(WAVES["pulse"]) + ".options reltol=1e-5 abstol=1e-14 vntol=1e-9 trtol=1\n.tran 2u 400u\n.end")
    add("rc_tran_current_pulse", "rcl", "isrc pulse\nI1 0 n1 PULSE(0 1m 10u 1u 1u 50u 100u)\nR1 n1 0 1k\nC1 n1 0 10n\n.tran 1u 200u\n.end")
    add("rc_tran_nodeset_op", "rcl", "nodeset\nV1 in 0 5\nR1 in out 1k\nR2 out 0 1k\n.nodeset V(out)=2\n.op\n.end")
    add("rc_temp_card", "rcl", "temp card\nV1 in 0 1\nR1 in out 1k tc1=2e-3\nR2 out 0 1k\n.temp 85\n.op\n.end")
    add("rc_options_tnom", "rcl", "tnom\nV1 in 0 1\nR1 in out 1k tc1=2e-3\nR2 out 0 1k\n.options tnom=50 temp=75\n.op\n.end")
    # resistor / capacitor / inductor models and instance parameters
    add("r_model_geom", "rcl", "resistor model\nV1 in 0 1\nR1 in out rm w=2u l=20u\nR2 out 0 1k\n.model rm R rsh=100 narrow=0.2u tc1=1e-3\n.op\n.end")
    add("r_noisy_ac", "rcl", "resistor noisy ac\nV1 in 0 DC 0 AC 1\nR1 in out 1k\nR2 out 0 1k noisy=1\n.ac dec 3 10 1k\n.noise v(out) V1 dec 3 10 1k\n.end")
    add("c_model_geom", "rcl", "cap model\nV1 in 0 DC 0 PULSE(0 1 1u 1n 1n 50u 100u)\nR1 in out 1k\nC1 out 0 cm w=10u l=10u\n.model cm C cj=1e-4 cjsw=1e-12 defw=1u narrow=0\n.tran 1u 100u\n.end")
    add("c_tc", "rcl", "cap tc\nV1 in 0 DC 0 AC 1\nR1 in out 1k\nC1 out 0 1u tc1=1e-3 tc2=1e-5\n.temp 50\n.ac dec 3 10 10k\n.end")
    add("l_series_rl", "rcl", "L series\nV1 in 0 DC 0 PULSE(0 1 1u 10n 10n 100u 200u)\nR1 in a 10\nL1 a 0 1m ic=0\n.tran 1u 100u UIC\n.end")
    add("l_tc_ac", "rcl", "L ac\nV1 in 0 DC 0 AC 1\nR1 in a 100\nL1 a 0 10m tc1=1e-3\n.ac dec 5 100 100k\n.end")
    add("k_transformer_ac", "rcl", "coupled L\nV1 in 0 DC 0 AC 1\nR1 in p 10\nL1 p 0 10m\nL2 s 0 10m\nK1 L1 L2 0.95\nRL s 0 100\n.ac dec 5 100 100k\n.end")
    add("k_transformer_tran", "rcl", "coupled L tran\nV1 in 0 SIN(0 5 1k)\nR1 in p 10\nL1 p 0 10m\nL2 s 0 40m\nK1 L1 L2 0.98\nRL s 0 200\n.tran 20u 3m\n.end")
    add("k_three_winding", "rcl", "3 coupled\nV1 in 0 DC 0 AC 1\nR1 in p 10\nL1 p 0 10m\nL2 s 0 10m\nL3 t 0 5m\nK12 L1 L2 0.9\nK13 L1 L3 0.8\nK23 L2 L3 0.7\nR2 s 0 100\nR3 t 0 100\n.ac dec 3 100 10k\n.end")
    add("rlc_series_ac", "rcl", "RLC series\nV1 in 0 DC 0 AC 1\nR1 in a 10\nL1 a b 1m\nC1 b 0 1u\n.ac dec 20 100 100k\n.end")
    add("rlc_series_pz", "rcl", "RLC series pz\nV1 in 0 DC 0 AC 1\nR1 in a 10\nL1 a b 1m\nC1 b 0 1u\n.pz in 0 b 0 vol pz\n.end")
    add("rlc_tran_ring", "rcl", "RLC ring\nV1 in 0 PULSE(0 1 0 1n 1n 1 2)\nR1 in a 5\nL1 a b 1m\nC1 b 0 1u\n.tran 1u 1m\n.end")
    # ------------------------------------------------------------ dependent sources / behavioural
    dep = "dep sources\nV1 in 0 DC 1 AC 1\nR1 in 0 1k\n%s\nRL out 0 1k\n.op\n.ac dec 3 100 10k\n.tf v(out) V1\n.end"
    for k, line in {
        "vcvs": "E1 out 0 in 0 5", "vccs": "G1 0 out in 0 2m", "cccs": "F1 0 out V1 3", "ccvs": "H1 out 0 V1 1k",
        "vcvs_poly1": "E1 out 0 POLY(1) in 0 0 2 0.1", "vccs_poly2": "G1 0 out POLY(2) in 0 in 0 0 1m 0 0 1u",
        "vcvs_table": "E1 out 0 TABLE {v(in)} = (0 0) (1 2) (2 3)", "vccs_value": "G1 0 out VALUE={v(in)*2m}",
        "vcvs_value": "E1 out 0 VALUE={2*v(in)+0.1*v(in)*v(in)}", "ccvs_poly": "H1 out 0 POLY(1) V1 0 1k 10",
        "cccs_poly": "F1 0 out POLY(1) V1 0 3 0.5",
        "bsrc_v": "B1 out 0 V=2*v(in)+sin(v(in))", "bsrc_i": "B1 0 out I=v(in)*1m",
        "bsrc_cond": "B1 out 0 V=v(in)>0.5 ? 3 : 1", "bsrc_tanh": "B1 out 0 V=tanh(2*v(in))+exp(0.1*v(in))",
        "bsrc_funcs": "B1 out 0 V=sqrt(abs(v(in)))+atan(v(in))+log(1+v(in))+pwr(v(in),1.5)",
        "bsrc_minmax": "B1 out 0 V=min(v(in),0.5)+max(v(in),2)+limit(v(in),0,0.8)",
    }.items():
        add("dep_%s" % k, "dep", dep % line)
    add("dep_bsrc_ddt_tran", "dep", "ddt\nV1 in 0 SIN(0 1 1k)\nR1 in 0 1k\nB1 out 0 V=ddt(v(in))*1m\nRL out 0 1k\n.tran 10u 2m\n.end")
    add("dep_bsrc_time", "dep", "time\nB1 out 0 V=sin(2*3.14159*1k*time)\nRL out 0 1k\n.tran 10u 2m\n.end")
    add("dep_bsrc_temper", "dep", "temper\nB1 out 0 V=1+0.01*temper\nRL out 0 1k\n.dc temp 0 100 25\n.end")
    add("dep_vcvs_opamp_inv", "dep", "ideal opamp\nV1 in 0 DC 0 AC 1\nRIN in m 1k\nRF m out 10k\nE1 out 0 0 m 1e5\nRL out 0 10k\n.ac dec 3 10 1meg\n.tf v(out) V1\n.op\n.end")
    add("dep_value_ddt_ac", "dep", "g ddt ac\nV1 in 0 DC 0 AC 1\nG1 0 out in 0 VALUE={ddt(v(in))*1u}\nRL out 0 1k\n.ac dec 3 100 100k\n.end")
    add("dep_param_func", "dep", "param func\n.param gain=4 off=0.25\n.func scale(x)={gain*x+off}\nV1 in 0 1\nB1 out 0 V=scale(v(in))\nRL out 0 1k\n.op\n.end")
    add("dep_if_else", "dep", "if else\n.param sel=1\nV1 in 0 1\n.if (sel>0)\nR1 in out 1k\n.else\nR1 in out 2k\n.endif\nR2 out 0 1k\n.op\n.end")
    add("dep_subckt_param", "dep", "subckt params\n.subckt div a b gain=2 rtop=1k\nR1 a m {rtop}\nR2 m b {rtop*gain}\n.ends\nV1 in 0 3\nX1 in 0 div gain=3 rtop=2k\nX2 in 0 div\n.op\n.end")
    add("dep_global_node", "dep", "global\n.global gnd1\n.subckt s a\nR1 a gnd1 1k\n.ends\nV1 in 0 2\nVg gnd1 0 1\nX1 in s\n.op\n.end")
    add("dep_nested_subckt", "dep", "nested\n.subckt inner a b\nR1 a b 1k\n.ends\n.subckt outer a b\nX1 a m inner\nX2 m b inner\n.ends\nV1 in 0 4\nX1 in out outer\nRL out 0 2k\n.op\n.end")
    # ------------------------------------------------------------ switches
    add("sw_vswitch_dc", "switch", "vswitch\nV1 in 0 PULSE(0 1 0 1u 1u 50u 100u)\nV2 vin 0 5\nS1 vin out in 0 swm\nRL out 0 1k\n.model swm SW(Vt=0.5 Vh=0.1 Ron=10 Roff=1e6)\n.tran 1u 200u\n.end")
    add("sw_vswitch_op", "switch", "vswitch op\nV1 in 0 1\nV2 vin 0 5\nS1 vin out in 0 swm\nRL out 0 1k\n.model swm SW(Vt=0.5 Vh=0 Ron=10 Roff=1e6)\n.op\n.end")
    add("sw_iswitch_tran", "switch", "iswitch\nV1 vin 0 5\nVs c 0 PULSE(0 1m 10u 1u 1u 40u 100u)\nW1 vin out Vs wm\nRL out 0 1k\n.model wm CSW(It=0.5m Ih=0.1m Ron=10 Roff=1e6)\n.tran 1u 200u\n.end")
    add("sw_ac_small_signal", "switch", "switch ac\nV1 in 0 DC 1 AC 1\nV2 vin 0 DC 5\nS1 vin out in 0 swm\nRL out 0 1k\n.model swm SW(Vt=0.5 Vh=0.1 Ron=10 Roff=1e6)\n.ac dec 3 10 1k\n.end")
    # ------------------------------------------------------------ diode
    dio = lambda extra="": "diode bench\nV1 in 0 DC 0.7 AC 1\nR1 in a 100\nD1 a 0 dm %s\nVd d 0 DC 0\n.model dm D(IS=1e-14 N=1.05 RS=5 CJO=2p VJ=0.7 M=0.4 TT=2n BV=40 IBV=1e-5 EG=1.11 XTI=3 KF=1e-16 AF=1)\n" % extra
    for k in ("op", "ac_dec", "noise", "tf", "pz_vol_pz", "sens_dc"):
        add("diode_%s" % k, "diode", dio() + acs("a", "V1")[k].replace(".pz in 0", ".pz in 0") + "\n.end")
    add("diode_dc_fwd", "diode", "dio dc\nV1 in 0 0\nR1 in a 100\nD1 a 0 dm\n.model dm D(IS=1e-14 N=1.05 RS=5)\n.dc V1 0 1.2 0.05\n.end")
    add("diode_dc_rev_breakdown", "diode", "dio bv\nV1 in 0 0\nR1 in a 1k\nD1 0 a dm\n.model dm D(IS=1e-14 BV=5.1 IBV=1e-3 RS=2)\n.dc V1 0 8 0.25\n.end")
    add("diode_temp_sweep", "diode", "dio temp\nI1 0 a 1m\nD1 a 0 dm\n.model dm D(IS=1e-14 N=1 EG=1.11 XTI=3)\n.dc temp -40 120 20\n.end")
    add("diode_area_m", "diode", "dio area\nV1 in 0 0.6\nD1 in 0 dm 3\nD2 in 0 dm area=2 m=2\n.model dm D(IS=1e-14 RS=1)\n.op\n.end")
    add("diode_tran_rect", "diode", "rectifier\nV1 in 0 SIN(0 5 1k)\nD1 in out dm\nC1 out 0 10u\nRL out 0 1k\n.model dm D(IS=1e-14 RS=1 CJO=5p TT=5n)\n.tran 10u 5m\n.end")
    add("diode_tran_recovery", "diode", "dio recovery\nV1 in 0 PULSE(5 -5 1u 1n 1n 5u 20u)\nR1 in a 1k\nD1 a 0 dm\n.model dm D(IS=1e-14 TT=20n CJO=1p)\n.tran 0.1u 10u\n.end")
    add("diode_disto", "diode", "dio disto\nV1 in 0 DC 0.6 AC 1 DISTOF1 1\nR1 in a 100\nD1 a 0 dm\n.model dm D(IS=1e-14 N=1)\n.disto dec 2 100 10k\n.end")
    add("diode_zener_clamp", "diode", "zener clamp\nV1 in 0 SIN(0 12 1k)\nR1 in a 1k\nD1 0 a dz\nD2 a 0 dz\n.model dz D(IS=1e-14 BV=6.8 IBV=1m RS=5)\n.tran 10u 2m\n.end")
    add("diode_ac_cap_bias", "diode", "dio cj bias\nV1 in 0 DC -3 AC 1\nR1 in a 1k\nD1 0 a dm\n.model dm D(IS=1e-14 CJO=5p VJ=0.6 M=0.5 FC=0.5)\n.ac dec 3 1k 100meg\n.end")
    add("diode_level3_shot", "diode", "dio noise\nV1 in 0 DC 0.65 AC 1\nR1 in a 100\nD1 a 0 dm\n.model dm D(IS=1e-14 N=1.1 KF=1e-14 AF=1.2)\n.noise v(a) V1 dec 3 1 100k\n.end")
    # ------------------------------------------------------------ BJT
    bjt_model = ".model qn NPN(IS=1e-15 BF=120 BR=4 NF=1 NR=1 VAF=80 VAR=20 IKF=0.05 IKR=0.02 ISE=1e-14 NE=1.5 ISC=1e-14 NC=2 RB=80 RBM=20 IRB=1e-4 RE=1 RC=5 CJE=1p VJE=0.75 MJE=0.33 CJC=0.6p VJC=0.7 MJC=0.4 XCJC=0.5 TF=0.3n XTF=2 VTF=5 ITF=0.05 TR=20n CJS=1p VJS=0.6 MJS=0.4 EG=1.11 XTI=3 XTB=1.5 KF=1e-16 AF=1 FC=0.5)\n"
    bench = "BJT CE\nVCC vcc 0 12\nVin in 0 DC 0.7 AC 1 DISTOF1 1\nRB in b 1k\nRC vcc c 2k\nRE e 0 100\nCE e 0 100u\nQ1 c b e qn\n" + bjt_model
    add("bjt_op", "bjt", bench + ".op\n.end")
    add("bjt_dc_sweep", "bjt", bench.replace("Vin in 0 DC 0.7 AC 1 DISTOF1 1", "Vin in 0 0.7") + ".dc Vin 0.5 0.9 0.02\n.end")
    add("bjt_dc_family", "bjt", "bjt family\nVCE c 0 0\nIB 0 b 20u\nQ1 c b 0 qn\n" + bjt_model + ".dc VCE 0 10 0.25 IB 10u 50u 20u\n.end")
    for k in ("ac_dec", "noise", "tf", "pz_vol_pz", "sens_dc", "sens_ac"):
        add("bjt_%s" % k, "bjt", bench + acs("c", "Vin", "in")[k] + "\n.end")
    add("bjt_disto", "bjt", bench + ".disto dec 2 1k 100k\n.end")
    add("bjt_disto_2tone", "bjt", bench.replace("DISTOF1 1", "DISTOF1 1 DISTOF2 0.5") + ".disto dec 2 1k 100k 0.9\n.end")
    add("bjt_tran_switch", "bjt", "bjt switch\nVCC vcc 0 5\nVin in 0 PULSE(0 5 5n 1n 1n 100n 300n)\nRB in b 1k\nRC vcc c 500\nQ1 c b 0 qn\n" + bjt_model + ".tran 1n 400n\n.end")
    add("bjt_tran_ce_sine", "bjt", bench.replace("DC 0.7 AC 1 DISTOF1 1", "DC 0.7 SIN(0.7 0.01 10k)") + ".tran 2u 300u\n.end")
    add("bjt_pnp_op", "bjt", "pnp\nVCC vcc 0 -10\nVB b 0 -0.7\nRC c 0 1k\nRE vcc e 10\nQ1 c b e qp\n.model qp PNP(IS=2e-15 BF=60 BR=2 VAF=50 RE=2 RC=4 CJE=1p CJC=1p TF=0.5n)\n.op\n.end")
    add("bjt_substrate_4t", "bjt", "bjt 4 term\nVCC vcc 0 5\nVS s 0 -2\nVB b 0 0.7\nRC vcc c 1k\nQ1 c b 0 s qn\n" + bjt_model + ".op\n.end")
    add("bjt_area_m", "bjt", "bjt area\nVCC vcc 0 5\nVB b 0 0.65\nRC vcc c 1k\nQ1 c b 0 qn 2\nQ2 c b 0 qn area=1 m=2\n" + bjt_model + ".op\n.end")
    add("bjt_temp", "bjt", "bjt temp\nVCC vcc 0 5\nVB b 0 0.65\nRC vcc c 1k\nQ1 c b 0 qn\n" + bjt_model + ".dc temp -25 125 25\n.end")
    add("bjt_off_ic", "bjt", "bjt ic\nVCC vcc 0 5\nRC vcc c 1k\nRB vcc b 100k\nQ1 c b 0 qn OFF\n" + bjt_model + ".op\n.end")
    add("bjt_lateral_pnp_gummel", "bjt", "bjt gummel\nVBE b 0 0.2\nVC c 0 1\nQ1 c b 0 qn\n" + bjt_model + ".dc VBE 0.2 0.9 0.02\n.end")
    add("bjt_vbic_op", "bjt", "vbic\nVCC vcc 0 5\nVB b 0 0.8\nRC vcc c 1k\nQ1 c b 0 0 qv\n.model qv NPN(LEVEL=4 IS=1e-16 BF=100 VEF=50 RCX=10 RBX=20 CJE=1p CJC=1p TF=1n)\n.op\n.dc VB 0.6 0.9 0.05\n.end")
    add("bjt_vbic_ac", "bjt", "vbic ac\nVCC vcc 0 5\nVB b 0 DC 0.8 AC 1\nRC vcc c 1k\nQ1 c b 0 0 qv\n.model qv NPN(LEVEL=4 IS=1e-16 BF=100 VEF=50 RCX=10 RBX=20 CJE=1p CJC=1p TF=1n)\n.ac dec 3 1meg 1g\n.end")
    add("bjt_hicum2_op", "bjt", "hicum2\nVCC vcc 0 3\nVB b 0 0.85\nRC vcc c 500\nQ1 c b 0 0 qh\n.model qh NPN(LEVEL=8)\n.op\n.end")
    # ------------------------------------------------------------ MOSFET levels
    def mos(level, extra="", pol="nmos", w="10u", l="1u"):
        return ".model mm %s(LEVEL=%s %s)\n" % (pol, level, extra)
    m1 = "KP=50u VTO=0.8 GAMMA=0.4 PHI=0.65 LAMBDA=0.03 CBD=5f CBS=5f CGSO=0.3n CGDO=0.3n CGBO=0.1n RSH=10 CJ=1e-4 MJ=0.5 CJSW=1e-10 MJSW=0.33 PB=0.8 JS=1e-8 TOX=20n"
    m2 = "VTO=0.8 KP=50u GAMMA=0.4 PHI=0.65 LAMBDA=0.03 TOX=20n NSUB=1e16 UEXP=0.1 UCRIT=1e4 VMAX=5e4 NEFF=1 XJ=0.2u CGSO=0.3n CGDO=0.3n"
    m3 = "VTO=0.8 KP=50u GAMMA=0.4 PHI=0.65 TOX=20n NSUB=1e16 THETA=0.05 ETA=0.1 KAPPA=0.2 VMAX=1e5 XJ=0.2u CGSO=0.3n CGDO=0.3n"
    m6 = "VTO=0.8 KV=2 NV=0.5 KC=5e-5 NC=1 GAMMA=0.4 PHI=0.65 LAMBDA=0.03 LAMBDA1=0 SIGMA=0.01 TOX=20n CGSO=0.3n CGDO=0.3n"
    mbench = "MOS CS\nVDD vdd 0 5\nVin in 0 DC 1.5 AC 1 DISTOF1 1\nRG in g 100\nRD vdd d 5k\nRS s 0 500\nCS s 0 100u\nM1 d g s 0 mm W=20u L=1u\n"
    for lv, par in (("1", m1), ("2", m2), ("3", m3), ("6", m6)):
        mdl = ".model mm NMOS(LEVEL=%s %s)\n" % (lv, par)
        add("mos%s_op" % lv, "mos", mbench + mdl + ".op\n.end")
        add("mos%s_dc_id_vgs" % lv, "mos", "mos id-vgs\nVDD d 0 3\nVG g 0 0\nM1 d g 0 0 mm W=20u L=2u\n" + mdl + ".dc VG 0 3 0.1\n.end")
        add("mos%s_dc_id_vds" % lv, "mos", "mos id-vds\nVD d 0 0\nVG g 0 2\nM1 d g 0 0 mm W=20u L=2u\n" + mdl + ".dc VD 0 5 0.1 VG 1 3 1\n.end")
        add("mos%s_ac" % lv, "mos", mbench + mdl + ".ac dec 3 1k 100meg\n.noise v(d) Vin dec 3 10 1meg\n.end")
        add("mos%s_tran" % lv, "mos", "mos inv\nVDD vdd 0 5\nVin in 0 PULSE(0 5 1n 0.5n 0.5n 5n 12n)\nM1 out in 0 0 mm W=20u L=1u\nRL vdd out 5k\nCL out 0 100f\n" + mdl + ".tran 0.1n 30n\n.end")
        add("mos%s_tf_sens" % lv, "mos", mbench + mdl + ".tf v(d) Vin\n.sens v(d)\n.end")
    add("mos1_disto", "mos", mbench + ".model mm NMOS(LEVEL=1 %s)\n" % m1 + ".disto dec 2 1k 1meg\n.end")
    add("mos1_disto_2tone", "mos", (mbench + ".model mm NMOS(LEVEL=1 %s)\n" % m1).replace("DISTOF1 1", "DISTOF1 1 DISTOF2 0.5") + ".disto dec 2 1k 1meg 0.9\n.end")
    add("mos1_pmos_op", "mos", "pmos\nVDD vdd 0 -5\nVG g 0 -2\nM1 d g vdd vdd mp W=20u L=1u\nRD d 0 5k\n.model mp PMOS(LEVEL=1 KP=20u VTO=-0.8 LAMBDA=0.02 GAMMA=0.4)\n.op\n.end")
    add("mos_body_effect_dc", "mos", "body\nVD d 0 3\nVG g 0 3\nVB b 0 0\nM1 d g 0 b mm W=20u L=2u\n.model mm NMOS(LEVEL=1 KP=50u VTO=0.8 GAMMA=0.5 PHI=0.7)\n.dc VB -4 0 0.5\n.end")
    add("mos_ad_as_pd_ps", "mos", "mos geom\nVDD vdd 0 5\nVin in 0 PULSE(0 5 1n 0.5n 0.5n 5n 12n)\nM1 out in 0 0 mm W=20u L=1u AD=40p AS=40p PD=24u PS=24u\nRL vdd out 5k\n.model mm NMOS(LEVEL=1 KP=50u VTO=0.8 CJ=1e-4 CJSW=1e-10 PB=0.8 MJ=0.5)\n.tran 0.1n 20n\n.end")
    add("mos_m_nrd_nrs", "mos", "mos m\nVDD vdd 0 5\nVG g 0 3\nM1 vdd g s 0 mm W=20u L=1u M=3 NRD=2 NRS=2\nRS s 0 1k\n.model mm NMOS(LEVEL=1 KP=50u VTO=0.8 RSH=50)\n.op\n.end")
    add("mos_bsim3_op", "mos", "bsim3 default\nVDD vdd 0 3\nVG g 0 1.5\nRD vdd d 1k\nM1 d g 0 0 mb W=10u L=0.5u\n.model mb NMOS(LEVEL=8 VERSION=3.3.0)\n.op\n.dc VG 0 3 0.25\n.end")
    add("mos_bsim4_op", "mos", "bsim4 default\nVDD vdd 0 1.8\nVG g 0 1\nRD vdd d 1k\nM1 d g 0 0 mb W=10u L=0.18u\n.model mb NMOS(LEVEL=14 VERSION=4.8.0)\n.op\n.dc VG 0 1.8 0.2\n.end")
    add("mos_bsimsoi_op", "mos", "bsimsoi default\nVDD vdd 0 1.8\nVG g 0 1\nRD vdd d 1k\nM1 d g 0 0 mb W=10u L=0.18u\n.model mb NMOS(LEVEL=10)\n.op\n.end")
    add("mos_hisim2_op", "mos", "hisim2 default\nVDD vdd 0 1.2\nVG g 0 1\nRD vdd d 1k\nM1 d g 0 0 mb W=10u L=0.5u\n.model mb NMOS(LEVEL=68)\n.op\n.end")
    add("negative_mos_level44_ekv_not_in_ngspice42", "mos", "ekv default\nVDD vdd 0 3\nVG g 0 1.5\nRD vdd d 1k\nM1 d g 0 0 mb W=10u L=1u\n.model mb NMOS(LEVEL=44)\n.op\n.end")
    add("vdmos_op", "mos", "vdmos\nVDD vdd 0 10\nVG g 0 5\nRD vdd d 5\nM1 d g 0 0 vm\n.model vm VDMOS(Vto=3 Kp=2 Rd=0.1 Rs=0.05 Lambda=0.01 Cgdmax=200p Cgdmin=20p Cgs=500p Cjo=300p Rb=0.02 Is=1e-12 Bv=100)\n.op\n.dc VG 0 8 0.5\n.end")
    add("vdmos_tran", "mos", "vdmos tran\nVDD vdd 0 10\nVin in 0 PULSE(0 8 10n 5n 5n 200n 500n)\nRG in g 10\nRD vdd d 5\nM1 d g 0 0 vm\n.model vm VDMOS(Vto=3 Kp=2 Rd=0.1 Rs=0.05 Cgdmax=200p Cgdmin=20p Cgs=500p Cjo=300p Rb=0.02 Is=1e-12 tt=50n)\n.tran 2n 600n\n.end")
    # ------------------------------------------------------------ JFET / MESFET / HFET
    jb = "JFET CS\nVDD vdd 0 12\nVin in 0 DC -1 AC 1 DISTOF1 1\nRG in g 100\nRD vdd d 2k\nRS s 0 200\nJ1 d g s jm\n.model jm NJF(VTO=-2 BETA=1m LAMBDA=0.02 RD=10 RS=10 CGS=2p CGD=1p PB=0.8 IS=1e-14 KF=1e-18 AF=1 B=1 FC=0.5)\n"
    add("jfet_op", "jfet", jb + ".op\n.end")
    add("jfet_dc_family", "jfet", "jfet fam\nVD d 0 0\nVG g 0 0\nJ1 d g 0 jm\n.model jm NJF(VTO=-2 BETA=1m LAMBDA=0.02)\n.dc VD 0 8 0.2 VG -2 0 0.5\n.end")
    for k in ("ac_dec", "noise", "tf", "sens_dc"):
        add("jfet_%s" % k, "jfet", jb + acs("d", "Vin", "in")[k] + "\n.end")
    add("jfet_disto", "jfet", jb + ".disto dec 2 1k 1meg\n.end")
    add("jfet_tran", "jfet", jb.replace("DC -1 AC 1 DISTOF1 1", "DC -1 SIN(-1 0.2 100k)") + ".tran 0.2u 40u\n.end")
    add("jfet_pjf", "jfet", "pjf\nVDD vdd 0 -12\nVG g 0 1\nRD d 0 2k\nJ1 d g vdd pj\n.model pj PJF(VTO=2 BETA=1m LAMBDA=0.02)\n.op\n.end")
    add("jfet_level2_parker", "jfet", "jfet2\nVDD vdd 0 12\nVG g 0 -1\nRD vdd d 2k\nJ1 d g 0 jm\n.model jm NJF(LEVEL=2 VTO=-2 BETA=1m LAMBDA=0.02 VBI=1 CGS=2p CGD=1p)\n.op\n.dc VG -2 0 0.25\n.end")
    add("mes_nmf_op", "mes", "mesfet\nVDD vdd 0 5\nVG g 0 -0.5\nRD vdd d 200\nZ1 d g 0 mz\n.model mz NMF(LEVEL=1 VTO=-1.5 BETA=5m B=0.3 ALPHA=3 LAMBDA=0.05 CGS=0.5p CGD=0.1p)\n.op\n.dc VG -1.5 0 0.25\n.end")
    add("mes_nmf_ac", "mes", "mesfet ac\nVDD vdd 0 5\nVG g 0 DC -0.5 AC 1\nRD vdd d 200\nZ1 d g 0 mz\n.model mz NMF(LEVEL=1 VTO=-1.5 BETA=5m B=0.3 ALPHA=3 LAMBDA=0.05 CGS=0.5p CGD=0.1p)\n.ac dec 3 1meg 10g\n.end")
    add("mes_nmf_level2_tran", "mes", "mesfet l2\nVDD vdd 0 5\nVin g 0 PULSE(-1.5 0 1n 0.2n 0.2n 3n 8n)\nRD vdd d 200\nZ1 d g 0 mz\n.model mz NMF(LEVEL=2 VTO=-1.5 BETA=5m B=0.3 ALPHA=3 LAMBDA=0.05 CGS=0.5p)\n.tran 0.05n 12n\n.end")
    add("hfet_op", "mes", "hfet\nVDD vdd 0 3\nVG g 0 0.2\nRD vdd d 200\nZ1 d g 0 hm\n.model hm NHFET(VTO=-0.7 RD=1 RS=1)\n.op\n.end")
    add("mesa_op", "mes", "mesa\nVDD vdd 0 3\nVG g 0 0.2\nRD vdd d 200\nZ1 d g 0 mzz\n.model mzz NMF(LEVEL=3 VTO=-0.7 LAMBDA=0.05 RD=1 RS=1 B=0.3)\n.op\n.end")
    # ------------------------------------------------------------ transmission lines
    tl = "tline\nV1 in 0 PULSE(0 1 0 1n 1n 20n 50n) AC 1\nRS in a 50\n%s\nRL b 0 100\n"
    add("t_lossless_tran", "tline", tl % "T1 a 0 b 0 Z0=50 TD=5n" + ".tran 0.2n 60n\n.end")
    add("t_lossless_ac", "tline", tl % "T1 a 0 b 0 Z0=50 F=100meg NL=0.25" + ".ac dec 5 1meg 1g\n.end")
    add("t_lossless_op_tf", "tline", tl % "T1 a 0 b 0 Z0=50 TD=5n" + ".op\n.tf v(b) V1\n.end")
    add("o_ltra_tran", "tline", tl % "O1 a 0 b 0 lm" + ".model lm LTRA(R=2 L=250n C=100p LEN=1)\n.tran 0.2n 60n\n.end")
    add("o_ltra_ac", "tline", tl % "O1 a 0 b 0 lm" + ".model lm LTRA(R=2 L=250n C=100p LEN=1)\n.ac dec 5 1meg 1g\n.end")
    add("u_urc_ac", "tline", "urc\nV1 in 0 DC 0 AC 1\nRS in a 50\nU1 a b 0 um L=100u N=6\nRL b 0 1meg\n.model um URC(K=2 FMAX=1g RPERL=1000 CPERL=1e-10)\n.ac dec 5 1k 1g\n.end")
    add("u_urc_tran", "tline", "urc tran\nV1 in 0 PULSE(0 1 0 1n 1n 50n 100n)\nRS in a 50\nU1 a b 0 um L=100u N=6\nRL b 0 1meg\n.model um URC(K=2 FMAX=1g RPERL=1000 CPERL=1e-10)\n.tran 1n 100n\n.end")
    add("y_txl_tran", "tline", "txl\nV1 in 0 PULSE(0 1 0 1n 1n 20n 50n)\nRS in a 50\nY1 a 0 b 0 ym LEN=0.5\nRL b 0 100\n.model ym TXL(R=2 L=250n C=100p G=0 length=1)\n.tran 0.2n 60n\n.end")
    add("y_txl_ac", "tline", "txl ac\nV1 in 0 DC 0 AC 1\nRS in a 50\nY1 a 0 b 0 ym\nRL b 0 100\n.model ym TXL(R=2 L=250n C=100p G=0 length=1)\n.ac dec 5 1meg 1g\n.end")
    add("p_cpl_tran", "tline", "cpl\nV1 in 0 PULSE(0 1 0 1n 1n 20n 50n)\nRS in a1 50\nRS2 a2 0 50\nP1 a1 a2 0 b1 b2 0 cm LEN=0.1\nRL1 b1 0 100\nRL2 b2 0 100\n.model cm CPL(R=1 0 1 L=2.5e-7 1e-7 2.5e-7 C=1e-10 -1e-11 1e-10 G=0 0 0 length=1)\n.tran 0.2n 60n\n.end")
    # ------------------------------------------------------------ source types and options
    add("src_ac_phase", "source", "ac phase\nV1 in 0 DC 0 AC 2 45\nR1 in out 1k\nC1 out 0 1u\n.ac dec 3 10 10k\n.end")
    add("src_isrc_ac", "source", "i ac\nI1 0 n1 DC 0 AC 1m\nR1 n1 0 1k\nC1 n1 0 1u\n.ac dec 3 10 10k\n.end")
    add("src_pulse_defaults", "source", "pulse default\nV1 in 0 PULSE(0 1)\nR1 in 0 1k\n.tran 1u 10u\n.end")
    add("src_sin_damped", "source", "sin damped\nV1 in 0 SIN(0 1 10k 0 50k 90)\nR1 in 0 1k\n.tran 1u 100u\n.end")
    add("src_pwl_td", "source", "pwl td\nV1 in 0 PWL(0 0 10u 1 20u 0) td=5u\nR1 in 0 1k\n.tran 1u 40u\n.end")
    add("src_tran_dc_value", "source", "tran dc value\nV1 in 0 DC 3 PULSE(0 1 0 1n 1n 1u 2u)\nR1 in out 1k\nR2 out 0 1k\n.op\n.tran 0.1u 4u\n.end")
    add("src_scale_option", "source", "scale\nV1 in 0 1\nR1 in out 1k\nR2 out 0 2k\n.options scale=1u\nM1 out in 0 0 mm W=10 L=2\n.model mm NMOS(LEVEL=1 KP=50u VTO=0.7)\n.op\n.end")
    add("opt_gmin_itl", "source", "options\nV1 in 0 5\nR1 in out 1k\nD1 out 0 dm\n.model dm D(IS=1e-14)\n.options gmin=1e-10 itl1=200 itl2=100 itl4=20 abstol=1e-13 vntol=1e-7 reltol=1e-4 pivtol=1e-14\n.op\n.end")
    add("opt_noopac_dcsweep_floating", "source", "floating\nV1 in 0 1\nR1 in a 1k\nC1 a b 1u\nR2 b 0 1k\n.op\n.end")
    add("opt_cshunt", "source", "cshunt\nV1 in 0 PULSE(0 1 0 1n 1n 10u 20u)\nR1 in out 1k\nR2 out 0 1k\n.options cshunt=1p rshunt=1e12\n.tran 0.1u 20u\n.end")
    # ------------------------------------------------------------ S-parameter / extra analyses
    add("sp_rc", "analysis", "sparam\nV1 in 0 DC 0 AC 1 portnum 1 z0 50\nR1 in out 50\nC1 out 0 10p\nV2 out2 0 DC 0 portnum 2 z0 50\nR2 out out2 0.001\n.sp dec 3 1meg 1g\n.end")
    add("pss_unsupported_marker", "analysis", "pss\nV1 in 0 SIN(0 1 1k)\nR1 in out 1k\nC1 out 0 100n\n.pss 1k 100 out 5 5 50 1e-7 uic\n.end")
    add("four_card_output", "analysis", "four\nV1 in 0 SIN(0 1 1k)\nR1 in out 1k\nC1 out 0 100n\n.four 1k v(out)\n.tran 10u 5m\n.end")
    add("meas_card_output", "analysis", "meas\nV1 in 0 PULSE(0 1 0 1u 1u 1m 2m)\nR1 in out 1k\nC1 out 0 100n\n.meas tran vmax MAX v(out)\n.tran 10u 3m\n.end")
    add("print_plot_cards", "analysis", "print plot\nV1 in 0 DC 1 AC 1\nR1 in out 1k\nR2 out 0 1k\n.print dc v(out)\n.plot ac vdb(out)\n.op\n.ac dec 2 10 1k\n.end")
    add("save_card", "analysis", "save\nV1 in 0 DC 1 AC 1\nR1 in out 1k\nR2 out 0 1k\n.save v(out)\n.op\n.end")
    add("multi_analysis_all", "analysis", "multi\nV1 in 0 DC 1 AC 1\nR1 in out 1k\nC1 out 0 1u\n.op\n.dc V1 0 2 0.5\n.ac dec 2 10 1k\n.tran 10u 1m\n.noise v(out) V1 dec 2 10 1k\n.tf v(out) V1\n.sens v(out)\n.pz in 0 out 0 vol pz\n.end")
    add("negative_singular", "negative", "singular\nV1 in 0 1\nR1 in a 1k\nI1 0 a 1m\nI2 a 0 2m\n.op\n.end")
    add("negative_unknown_model", "negative", "unknown model\nV1 in 0 1\nD1 in 0 nosuchmodel\n.op\n.end")
    add("negative_floating_node", "negative", "float\nV1 in 0 1\nR1 in a 1k\nC1 a b 1u\n.op\n.end")
    add("negative_empty_tran", "negative", "bad tran\nV1 in 0 1\nR1 in 0 1k\n.tran 1u 0\n.end")
    add("negative_vsource_loop", "negative", "vloop\nV1 a 0 1\nV2 a 0 2\nR1 a 0 1k\n.op\n.end")
    return DECKS


def write(outdir):
    os.makedirs(outdir, exist_ok=True)
    cases = []
    from .spicetext import scan
    for id_, fam, text in build():
        fn = os.path.join(outdir, id_ + ".cir")
        with open(fn, "w") as fh:
            fh.write(text)
        s = scan(text)
        cases.append(dict(id="fam/" + id_, path=fn, family=fam, analyses=sorted(set(s["analyses"]))))
    return cases
