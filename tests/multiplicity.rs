//! Multipliers, repeated parameters and controlling devices against ngspice 47.
use std::sync::atomic::AtomicBool;
use tokito_spice::{run, run_with, Limits};

/// Title, deck body, output and its last value.
const DECKS: &[(&str, &str, &str, f64)] = &[
    ("basic", "v1 in 0 1\nr0 in o 1k\n.subckt s a b\nr1 a b 1k\n.ends\nx1 o 0 s m=3\n.op", "v(o)", 0.25),
    ("paren", "v1 in 0 1\nr0 in o 1k\n.subckt s a b\nr1 a b 1k\n.ends\nx1 o 0 s params: m=3\n.op", "v(o)", 0.25),
    ("own m", "v1 in 0 1\nr0 in o 1k\n.subckt s a b\nr1 a b 1k m=5\n.ends\nx1 o 0 s m=3\n.op", "v(o)", 0.25),
    ("other params", "v1 in 0 1\nr0 in o 1k\n.subckt s a b r=1k\nr1 a b {r}\n.ends\nx1 o 0 s r=2k m=3\n.op", "v(o)", 0.39999999999999997),
    ("own param m", "v1 in 0 1\nr0 in o 1k\n.subckt s a b m=2\nr1 a b 1k m={m}\n.ends\nx1 o 0 s m=3\n.op", "v(o)", 0.25),
    ("own param unused", "v1 in 0 1\nr0 in o 1k\n.subckt s a b m=2\nr1 a b 1k\n.ends\nx1 o 0 s m=3\n.op", "v(o)", 0.5),
    ("local .param m", "v1 in 0 1\nr0 in o 1k\n.subckt s a b\n.param m=2\nr1 a b 1k\n.ends\nx1 o 0 s m=3\n.op", "v(o)", 0.5),
    ("two inst", "v1 in 0 1\nr0 in o 1k\n.subckt s a b\nr1 a b 1k\n.ends\nx1 o 0 s m=3\nx2 o 0 s\n.op", "v(o)", 0.2),
    ("nested own m", "v1 in 0 1\nr0 in o 1k\n.subckt s a b\nx9 a b t m=4\n.ends\n.subckt t a b\nr1 a b 1k\n.ends\nx1 o 0 s m=3\n.op", "v(o)", 0.25),
    ("inner first", "v1 in 0 1\nr0 in o 1k\n.subckt t a b q=1\nr1 a b 1k\n.ends\n.subckt s a b\nx9 a b t\n.ends\nx1 o 0 s m=3\n.op", "v(o)", 0.5),
    ("inner first m", "v1 in 0 1\nr0 in o 1k\n.subckt t a b q=1\nr1 a b 1k\n.ends\n.subckt s a b\nx9 a b t m=2\n.ends\nx1 o 0 s m=3\n.op", "v(o)", 0.25),
    ("i", "v1 in 0 1\nr0 in o 1k\n.subckt s a b\ni1 a b 1m\n.ends\nx1 o 0 s m=3\n.op", "v(o)", -2.0000000000000004),
    ("i own", "v1 in 0 1\nr0 in o 1k\n.subckt s a b\ni1 a b dc 1m m=2\n.ends\nx1 o 0 s m=3\n.op", "v(o)", -2.0000000000000004),
    ("g", "v1 in 0 1\nr0 in o 1k\n.subckt s a b\ng1 a b a b 1m\n.ends\nx1 o 0 s m=3\n.op", "v(o)", 0.25),
    ("e", "v1 in 0 1\nr0 in o 1k\n.subckt s a b\ne1 c 0 a b 2\nr1 a c 1k\n.ends\nx1 o 0 s m=3\n.op", "v(o)", -0.4999999999999998),
    ("f", "v1 in 0 1\nr0 in o 1k\n.subckt s a b\nv9 a c 0\nr1 c b 1k\nf1 a b v9 2\n.ends\nx1 o 0 s m=3\n.op", "v(o)", 0.04545454545454545),
    ("bi", "v1 in 0 1\nr0 in o 1k\n.subckt s a b\nb1 a b i=v(a,b)*1m\n.ends\nx1 o 0 s m=3\n.op", "v(o)", 0.25),
    ("bv", "v1 in 0 1\nr0 in o 1k\n.subckt s a b\nb1 c b v=v(a,b)*2\nr1 a c 1k\n.ends\nx1 o 0 s m=3\n.op", "v(o)", -0.4999999999999998),
    ("bv space", "v1 in 0 1\nr0 in o 1k\n.subckt s a b\nb1 c b v = v(a,b)*2\nr1 a c 1k\n.ends\nx1 o 0 s m=3\n.op", "v(o)", -0.4999999999999998),
    ("g value", "v1 in 0 1\nr0 in o 1k\n.subckt s a b\ng1 a b value={v(a,b)*1m}\n.ends\nx1 o 0 s m=3\n.op", "v(o)", 0.2499999999999999),
    ("g cur", "v1 in 0 1\nr0 in o 1k\n.subckt s a b\ng1 a b cur='v(a,b)*1m'\n.ends\nx1 o 0 s m=3\n.op", "v(o)", 0.2499999999999999),
    ("e value", "v1 in 0 1\nr0 in o 1k\n.subckt s a b\ne1 c b value={v(a,b)*2}\nr1 a c 1k\n.ends\nx1 o 0 s m=3\n.op", "v(o)", -0.4999999999999998),
    ("g table", "v1 in 0 1\nr0 in o 1k\n.subckt s a b\ng1 a b table {v(a,b)} = (0,0) (1,1m)\n.ends\nx1 o 0 s m=3\n.op", "v(o)", 0.2499999999999999),
    ("g poly", "v1 in 0 1\nr0 in o 1k\n.subckt s a b\ng1 a b poly(1) a b 0 1m\n.ends\nx1 o 0 s m=3\n.op", "v(o)", 0.25),
    ("d", "v1 in 0 1\nr0 in o 1k\n.subckt s a b\nd1 a b dm\n.model dm d\n.ends\nx1 o 0 s m=3\n.op", "v(o)", 0.6028196655679454),
    ("mos", "v1 in 0 1\nr0 in o 1k\n.subckt s a b\nm1 a a b b mm w=10u l=1u\n.model mm nmos level=1 vto=0.3\n.ends\nx1 o 0 s m=3\n.op", "v(o)", 0.8941099936941663),
    ("jfet", "v1 in 0 1\nr0 in o 1k\n.subckt s a b\nj1 a b b jm\n.model jm njf\n.ends\nx1 o 0 s m=3\n.op", "v(o)", 0.48686932782851794),
    ("rexpr", "v1 in 0 1\nr0 in o 1k\n.subckt s a b\nr1 a b r='1k+v(a)'\n.ends\nx1 o 0 s m=3\n.op", "v(o)", 0.2500468808579102),
    ("m expr", "v1 in 0 1\nr0 in o 1k\n.subckt s a b\nr1 a b 1k\n.ends\n.param k=2\nx1 o 0 s m={k+1}\n.op", "v(o)", 0.25),
    ("m spaced", "v1 in 0 1\nr0 in o 1k\n.subckt s a b\nr1 a b 1k\n.ends\nx1 o 0 s m = 3\n.op", "v(o)", 0.25),
    ("dup x", "v1 in 0 1\nr0 in o 1k\n.subckt s a b r=1k\nr1 a b {r}\n.ends\nx1 o 0 s r=2k r=3k\n.op", "v(o)", 0.75),
    ("dup hdr", "v1 in 0 1\nr0 in o 1k\n.subckt s a b r=1k\n.param r=4k\nr1 a b {r}\n.ends\nx1 o 0 s\n.op", "v(o)", 0.8),
    ("dup hdr+x", "v1 in 0 1\nr0 in o 1k\n.subckt s a b r=1k\n.param r=4k\nr1 a b {r}\n.ends\nx1 o 0 s r=2k\n.op", "v(o)", 0.6666666666666666),
    ("dup param", "v1 in 0 1\nr0 in o 1k\n.param r=1k\n.param r=3k\nr1 o 0 {r}\n.op", "v(o)", 0.75),
    ("dup inst", "v1 in 0 1\nr0 in o 1k\nr1 o 0 1k m=2 m=3\n.op", "v(o)", 0.25),
    ("dup model", "v1 in 0 1\nr0 in o 1k\nd1 o 0 dm\n.model dm d is=1e-14 is=1e-10\n.op", "v(o)", 0.4035282052959994),
    ("dup mosinst", "v1 in 0 1\nr0 in o 1k\nm1 o o 0 0 mm w=10u l=1u w=20u\n.model mm nmos level=1 vto=0.3\n.op", "v(o)", 0.9224989984526055),
    ("unk x", "v1 in 0 1\nr0 in o 1k\n.subckt s a b r=1k\nr1 a b {r}\n.ends\nx1 o 0 s zz=2 r=3k\n.op", "v(o)", 0.75),
    ("i m", "v1 in 0 1\nr0 in o 1k\ni1 0 o 1m m=3\n.op", "v(o)", 4.0),
    ("i dc m", "v1 in 0 1\nr0 in o 1k\ni1 0 o dc 1m ac 2 m=3\n.op", "v(o)", 4.0),
    ("g m", "v1 in 0 1\nr0 in o 1k\ng1 0 o in 0 1m m=3\n.op", "v(o)", 4.0),
    ("g gain", "v1 in 0 1\nr0 in o 1k\ng1 0 o in 0 gain=1m\n.op", "v(o)", 2.0),
    ("g gain m", "v1 in 0 1\nr0 in o 1k\ng1 0 o in 0 gain=1m m=2\n.op", "v(o)", 2.0),
    ("e gain", "v1 in 0 1\nr0 in o 1k\ne1 p 0 in 0 gain=2\nr2 p o 1k\n.op", "v(o)", 1.5),
    ("g poly m", "v1 in 0 1\nr0 in o 1k\ng1 0 o poly(1) in 0 0 1m m=3\n.op", "v(o)", 4.0),
    ("e poly m", "v1 in 0 1\nr0 in o 1k\ne1 p 0 poly(1) in 0 0 2 m=3\nr2 p o 1k\n.op", "v(o)", 1.5),
    ("e value m", "v1 in 0 1\nr0 in o 1k\ne1 p 0 value={v(in)} m=3\nr2 p o 1k\n.op", "v(o)", 2.0),
    ("e table m", "v1 in 0 1\nr0 in o 1k\ne1 p 0 table {v(in)} = (0,0) (1,2) m=3\nr2 p o 1k\n.op", "v(o)", 1.4749999999999996),
    ("b m", "v1 in 0 1\nr0 in o 1k\nb1 0 o i=v(in)*1m m=3\n.op", "v(o)", 4.0),
    ("d off m", "v1 in 0 1\nr0 in o 1k\nd1 o 0 dm off m=3\n.model dm d\n.op", "v(o)", 0.6028196270243547),
    ("dc i", "v1 in 0 1\nr0 in o 1k\ni1 0 o 1m m=3\n.dc i1 0 2m 1m", "v(o)", 7.0),
    ("i pulse", "r0 o 0 1k\ni1 0 o pulse(0 1m 0 1u 1u 1 2) m=3\n.tran 1u 10u", "v(o)", 3.0),
    ("i ac", "r0 o 0 1k\ni1 0 o dc 1m ac 2m m=3\n.ac lin 1 1k 1k", "v(o)", 6.0),
    ("c m", "v1 in 0 sin(0 1 1meg)\nr0 in o 1k\n.subckt s a b\nc1 a b 100p\n.ends\nx1 o 0 s m=3\n.options reltol=1e-6\n.tran 2n 2.3u", "v(o)", 0.3370039904442251),
    ("l m", "v1 in 0 sin(0 1 1meg)\nr0 in o 1k\n.subckt s a b\nl1 a b 100u\n.ends\nx1 o 0 s m=3\n.options reltol=1e-6\n.tran 2n 2.3u", "v(o)", -0.022035492262531875),
    ("c expr", "v1 in 0 sin(0 1 1meg)\nr0 in o 1k\nc1 o 0 c='100p*(1+v(o))'\n.options reltol=1e-6\n.tran 2n 2.3u", "v(o)", 0.7185633402485041),
    ("c bare", "v1 in 0 sin(0 1 1meg)\nr0 in o 1k\nc1 o 0 '100p*(1+v(o))'\n.options reltol=1e-6\n.tran 2n 2.3u", "v(o)", 0.7185633402485041),
    ("sub q expr", "v1 in 0 sin(0 1 1meg)\nr0 in o 1k\n.subckt s a b\nc1 a b q='100p*v(a,b)'\n.ends\nx1 o 0 s m=3\n.options reltol=1e-6\n.tran 2n 2.3u", "v(o)", 0.337003990444245),
    ("sub l expr", "v1 in 0 sin(0 1 1meg)\nr0 in o 1k\n.subckt s a b\nl1 a b l='100u*(1+v(a))'\n.ends\nx1 o 0 s m=3\n.options reltol=1e-6\n.tran 2n 2.3u", "v(o)", -0.01939083682413667),
    ("f m", "v1 in 0 5\nr1 in 0 1k\nf1 q 0 v1 2 m=3\nrq q 0 1k\n.op", "v(q)", 30.0),
    ("f gain m", "v1 in 0 5\nr1 in 0 1k\nf1 q 0 v1 gain=2 m=3\nrq q 0 1k\n.op", "v(q)", 10.0),
    ("m0", "v1 in 0 1\nr0 in o 1k\n.subckt s a b\nr1 a b 1k\n.ends\nx1 o 0 s m=0\n.op", "v(o)", 1.0),
    ("ic dup", "r1 a 0 1k\nc1 a 0 1u\n.ic v(a)=1 v(a)=2\n.tran 1n 5n uic", "v(a)", 1.9999900000249904),
    ("ic dup2", "r1 a 0 1k\nc1 a 0 1u\n.ic v(a)=1\n.ic v(a)=2\n.tran 1n 5n uic", "v(a)", 1.9999900000249904),
    ("r 1k 2k", "v1 in 0 5\nr1 in 0 1k 2k\n.op", "i(v1)", -0.0025),
    ("r 1k r=2k", "v1 in 0 5\nr1 in 0 1k r=2k\n.op", "i(v1)", -0.0025),
    ("r r= r=", "v1 in 0 5\nr1 in 0 r=1k r=2k\n.op", "i(v1)", -0.0025),
    ("c 1u c=2u", "r1 a 0 1k\nc1 a 0 1u c=2u ic=1\n.tran 1u 5m uic", "v(a)", 0.08208499439473742),
    ("c c=2u 1u", "r1 a 0 1k\nc1 a 0 c=2u ic=1 c=1u\n.tran 1u 5m uic", "v(a)", 0.006737944207473294),
    ("t dup", "v1 a 0 pulse(0 1 0 1p 1p 1 2)\nt1 a 0 b 0 z0=50 td=1n td=2n\nr1 b 0 50\n.tran 10p 1.5n", "v(b)", 0.0),
    ("defw w", "v1 a 0 1\nr1 a 0 rm l=10u\n.model rm r rsh=1 w=1u defw=2u\n.op", "i(v1)", -0.2),
    ("r w w", "v1 a 0 1\nr1 a 0 rm l=10u w=1u w=2u\n.model rm r rsh=1\n.op", "i(v1)", -0.2),
    ("f h", "v1 in 0 5\nr1 in p 1k\nh1 p 0 v1 10\nf1 0 q h1 2\nrq q 0 1k\n.op", "v(q)", 10.101010101010102),
    ("f e", "v1 in 0 5\nr1 in p 1k\ne1 p 0 in 0 .5\nf1 0 q e1 2\nrq q 0 1k\n.op", "v(q)", 5.0),
    ("f bv", "v1 in 0 5\nr1 in p 1k\nb1 p 0 v=v(in)/2\nf1 0 q b1 2\nrq q 0 1k\n.op", "v(q)", 5.0),
    ("w e", "v1 in 0 5\nr1 in p 1k\ne1 p 0 in 0 .5\nw1 q 0 e1 sm\nrq q in 1k\n.model sm csw it=1m ron=1 roff=1meg\n.op", "v(q)", 0.004995004995004996),
    ("poly e", "v1 in 0 5\nr1 in p 1k\ne1 p 0 in 0 .5\nf1 0 q poly(1) e1 0 2\nrq q 0 1k\n.op", "v(q)", 5.0),
    ("b i(e)", "v1 in 0 5\nr1 in p 1k\ne1 p 0 in 0 .5\nb1 0 q i=2*i(e1)\nrq q 0 1k\n.op", "v(q)", 5.0),
    ("c m0", "v1 in 0 5\nr1 in o 1k\nc1 o 0 1u m=0\nr2 o 0 1k m=0\n.op", "v(o)", 5.0),
    ("d m0 tran", "v1 in 0 pulse(0 5 0 1n 1n 1 2)\nr1 in o 1k\nd1 o 0 dm m=0\n.model dm d(is=1e-14 rs=10 cjo=1p tt=1n)\n.tran 1u 10u", "v(o)", 5.0),
    ("j m0", "v1 in 0 5\nr1 in o 1k\nj1 o in 0 mm m=0\n.model mm njf(rs=10 rd=10)\n.op", "v(o)", 5.0),
    ("bsim3 m0", "v1 in 0 5\nr1 in o 1k\nm1 o in 0 0 mm m=0 w=1u l=1u\n.model mm nmos(level=8)\n.op", "v(o)", 5.0),
    ("d m0", "v1 in 0 5\nr1 in o 1k\nd1 o 0 dm m=0\n.model dm d\n.op", "v(o)", 4.9999999950000005),
    ("q m0", "v1 in 0 5\nr1 in o 1k\nq1 o o 0 dm m=0\n.model dm npn\n.op", "v(o)", 5.0),
    ("m m0", "v1 in 0 5\nr1 in o 1k\nm1 o o 0 0 dm m=0\n.model dm nmos\n.op", "v(o)", 4.9999999950000005),
    ("table m g", "v1 in 0 5\nr1 o 0 1k\ng1 0 o table {v(in)} = (0,0) (10,1m) m=3\n.op", "v(o)", 1.5),
    ("sub F", "v1 in 0 5\nr0 in o 1k\n.subckt s a b\ne1 c 0 a 0 2\nr1 a c 1k\nf1 a 0 e1 0.1\n.ends\nx1 o 0 s m=2\n.op", "v(o)", -3.571428571428571),
    ("c m0 tran", "v1 in 0 pulse(0 1 0 1n 1n 1 2)\nr0 in o 1k\nc1 o 0 1n m=0\nc2 o 0 1n\n.tran 1n 10n", "v(o)", 0.00945497474756841),
    ("c m0 ic", "v1 in 0 pulse(0 1 0 1n 1n 1 2)\nr0 in o 1k\nc1 o 0 1n m=0 ic=0.5\nc2 o 0 1n ic=0.2\n.tran 1n 10n uic", "v(o)", 0.20746494088954703),
    ("c negative m0", "v1 in 0 pulse(0 1 0 1n 1n 1 2)\nr0 in o 1k\nc1 o 0 -1n m=0\nc2 o 0 1n\n.tran 1n 10n", "v(o)", 0.00945497474756841),
    ("x m0 c tran", "v1 in 0 pulse(0 1 0 1n 1n 1 2)\nr0 in o 1k\n.subckt s a b\nc1 a b 1n\n.ends\nx1 o 0 s m=0\nc2 o 0 1n\n.tran 1n 10n", "v(o)", 0.00945497474756841),
    ("r model 2k r=3k", "v1 in 0 1\nr0 in o 1k\nr1 o 0 rm 2k r=3k l=10u w=1u\n.model rm r rsh=1\n.op", "v(o)", 0.6666666666666666),
    ("r 2k model r=3k", "v1 in 0 1\nr0 in o 1k\nr1 o 0 2k rm r=3k l=10u w=1u\n.model rm r rsh=1\n.op", "v(o)", 0.75),
    ("r 1k model 2k r=3k", "v1 in 0 1\nr0 in o 1k\nr1 o 0 1k rm 2k r=3k\n.model rm r rsh=1\n.op", "v(o)", 0.6666666666666666),
    ("r 1k model 2k", "v1 in 0 1\nr0 in o 1k\nr1 o 0 1k rm 2k\n.model rm r rsh=1\n.op", "v(o)", 0.6666666666666666),
    ("c model 2n c=3n", "v1 in 0 1\nr0 in o 1k\nc1 o 0 cm 2n c=3n ic=0\n.model cm c\n.tran 10n 2u uic", "v(o)", 0.6321212959854328),
    ("nested then r", "v1 in 0 1\nr0 in o 1k\n.subckt s a b\n.subckt t a b\nr1 a b 1k\n.ends\nr2 a b 1k\n.ends\nx1 o 0 s m=3\n.op", "v(o)", 0.5),
    ("r then nested", "v1 in 0 1\nr0 in o 1k\n.subckt s a b\nr2 a b 1k\n.subckt t a b\nr1 a b 1k\n.ends\nr3 a b 1k\n.ends\nx1 o 0 s m=3\n.op", "v(o)", 0.2),
    ("nested m=2", "v1 in 0 1\nr0 in o 1k\n.subckt s a b\n.subckt t a b\nr1 a b 1k\n.ends\nx9 a b t m=2\n.ends\nx1 o 0 s m=3\n.op", "v(o)", 0.3333333333333333),
    ("nested own m", "v1 in 0 1\nr0 in o 1k\n.subckt s a b\n.subckt t a b m=5\nr1 a b 1k\n.ends\nx9 a b t\n.ends\nx1 o 0 s m=3\n.op", "v(o)", 0.16666666666666666),
    ("nested own m, x m", "v1 in 0 1\nr0 in o 1k\n.subckt s a b\n.subckt t a b m=5\nr1 a b 1k\n.ends\nx9 a b t m=2\n.ends\nx1 o 0 s m=3\n.op", "v(o)", 0.3333333333333333),
    ("nested param", "v1 in 0 1\nr0 in o 1k\n.subckt s a b\n.subckt t a b q=5\nr1 a b 1k\n.ends\nx9 a b t q=2\n.ends\nx1 o 0 s m=3\n.op", "v(o)", 0.25),
    ("nested two x", "v1 in 0 1\nr0 in o 1k\n.subckt s a b\n.subckt t a b\nr1 a b 1k\n.ends\nx8 a b t m=2\nx9 a b t\n.ends\nx1 o 0 s m=3\n.op", "v(o)", 0.25),
    ("r 2k r=3k r=4k", "v1 in 0 1\nr0 in o 1k\nr1 o 0 2k r=3k r=4k\n.op", "v(o)", 0.75),
    ("r r=3k 2k r=4k", "v1 in 0 1\nr0 in o 1k\nr1 o 0 r=3k 2k r=4k\n.op", "v(o)", 0.6666666666666666),
    ("r 2k r=3k resistance=4k", "v1 in 0 1\nr0 in o 1k\nr1 o 0 2k r=3k resistance=4k\n.op", "v(o)", 0.75),
    ("r 2k 3k r=4k", "v1 in 0 1\nr0 in o 1k\nr1 o 0 2k 3k r=4k\n.op", "v(o)", 0.75),
    ("r resistance=2k r=3k", "v1 in 0 1\nr0 in o 1k\nr1 o 0 resistance=2k r=3k\n.op", "v(o)", 0.75),
    ("r 2k resistance=3k r=4k", "v1 in 0 1\nr0 in o 1k\nr1 o 0 2k resistance=3k r=4k\n.op", "v(o)", 0.8),
    ("r 2k tc1=0 r=3k r=4k", "v1 in 0 1\nr0 in o 1k\nr1 o 0 2k tc1=0 r=3k r=4k\n.op", "v(o)", 0.8),
    ("r model r=2k r=3k", "v1 in 0 1\nr0 in o 1k\nr1 o 0 rm r=2k r=3k\n.model rm r rsh=1\n.op", "v(o)", 0.75),
    ("c 2n c=3n c=4n", "v1 in 0 pulse(0 1 0 1n 1n 1 2)\nr0 in o 1k\nc1 o 0 2n c=3n c=4n\n.tran 10n 3u", "v(o)", 0.6320595892393661),
    ("c c=3n 2n c=4n", "v1 in 0 pulse(0 1 0 1n 1n 1 2)\nr0 in o 1k\nc1 o 0 c=3n 2n c=4n\n.tran 10n 3u", "v(o)", 0.7768147517931541),
    ("options tnom twice", "v1 in 0 1\nr0 in o 1k\nr1 o 0 1k tc1=0.01\n.options tnom=0 tnom=27\n.op", "v(o)", 0.5594713656387665),
    ("options temp twice", "v1 in 0 1\nr0 in o 1k\nr1 o 0 1k tc1=0.01\n.options temp=50 temp=80\n.op", "v(o)", 0.5515695067264573),
    ("options temp on two cards", "v1 in 0 1\nr0 in o 1k\nr1 o 0 1k tc1=0.01\n.options temp=50\n.options temp=80\n.op", "v(o)", 0.6047430830039526),
    ("options gmin twice", "v1 in 0 1\nr0 in o 1k\nd1 o 0 dm\n.model dm d(is=1e-30)\n.options gmin=1e-3 gmin=1e-6\n.op", "v(o)", 0.5),
    ("options rshunt twice", "v1 in 0 1\nr0 in o 1k\n.options rshunt=1k rshunt=1meg\n.op", "v(o)", 0.5),
    ("options defl twice", "v1 in 0 1\nr0 in o 1k\nm1 o in 0 0 mm w=10u\n.model mm nmos(kp=1e-5 vto=0.1 ld=.2u)\n.options defl=2u defl=1u\n.op", "v(o)", 0.9746874990153126),
    ("options scale twice", "v1 in 0 1\nr0 in o 1k\nm1 o in 0 0 mm w=10u l=1u\n.model mm nmos(kp=1e-5 vto=0.1 ld=.2u)\n.options scale=2 scale=1\n.op", "v(o)", 0.9324999990575),
    ("temp after option", "v1 in 0 1\nr0 in o 1k\nr1 o 0 1k tc1=0.01\n.options temp=50\n.temp 80\n.op", "v(o)", 0.6047430830039526),
    ("temp before option", "v1 in 0 1\nr0 in o 1k\nr1 o 0 1k tc1=0.01\n.temp 80\n.options temp=50\n.op", "v(o)", 0.6047430830039526),
    ("b m0", "v1 in 0 1\nr0 in o 1k\nr2 o 0 1k\nb1 o 0 i=1m m=0\n.op", "v(o)", 0.5),
    ("b m-1", "v1 in 0 1\nr0 in o 1k\nr2 o 0 1k\nb1 o 0 i=0.1m m=-1\n.op", "v(o)", 0.55),
    ("bv m0", "v1 in 0 1\nr0 in o 1k\nb1 o 0 v=2 m=0\n.op", "v(o)", 0.0),
    ("x m0 b", "v1 in 0 1\nr0 in o 1k\nr2 o 0 1k\n.subckt s a b\nb1 a b i=1m\n.ends\nx1 o 0 s m=0\n.op", "v(o)", 0.5),
];

fn last(body: &str, name: &str) -> Result<f64, String> {
    let (plots, _) = run(&format!("t\n{body}\n.end\n"), &AtomicBool::new(false))?;
    let trace = plots.iter().rev().flat_map(|p| &p.traces);
    let mut found = trace.filter(|t| t.name == name);
    let found = found.next().ok_or_else(|| format!("no {name}"))?;
    Ok(*found.values.last().unwrap())
}

#[test]
fn decks_match_ngspice() {
    let mut wrong = Vec::new();
    for &(title, body, name, want) in DECKS {
        match last(body, name) {
            Ok(got) if (got - want).abs() <= 1e-6 * want.abs() + 1e-12 => (),
            got => wrong.push(format!("{title}: {name} {got:?}, ngspice {want:e}")),
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[test]
fn a_resistor_with_m_0_makes_no_noise() {
    let deck =
        |r1: &str| format!("v1 in 0 dc 1 ac 1\nr0 in o 1k\n{r1}\n.noise v(o) v1 lin 1 1k 1k");
    let quiet = last(&deck("r1 o 0 1k m=0"), "onoise_spectrum").unwrap();
    // ngspice prints NaN for `m=0`, and this value without the resistor.
    let alone = last(&deck("r1 o 0 1e18"), "onoise_spectrum").unwrap();
    assert!((quiet / alone - 1.).abs() < 1e-9, "{quiet} {alone}");
}

const STATZ: (&str, &str) = ("Z", "NMF LEVEL=1 VTO=-2 BETA=1m IS=1e-16");
const JFET2: (&str, &str) = ("J", "NJF LEVEL=2 VTO=-2 BETA=1m IS=1e-16");
const MESA: [(&str, (&str, &str)); 3] = [
    ("mesa l2", ("Z", "NMF LEVEL=2 VTO=-2 GGR=0 PHIB=1.0")),
    ("mesa l3", ("Z", "NMF LEVEL=3 VTO=-2 GGR=0 PHIB=1.0")),
    ("mesa l4", ("Z", "NMF LEVEL=4 VTO=-2 GGR=0 PHIB=1.0")),
];
const FIXED_GATE: &str = "Vdd d 0 5\nVg g 0 -5";
const HIGH_Z_GATE: &str = "Vdd d 0 5\nVg in 0 -5\nRg in g 10G";
const CURRENTS: [&str; 2] = ["i(vg)", "i(vdd)"];
const HIGH_Z_PROBES: [&str; 2] = ["v(g)", "i(vg)"];

fn fet_deck((prefix, model): (&str, &str), bias: &str, count: usize, params: &str) -> String {
    let devices = (1..=count)
        .map(|k| format!("{prefix}{k} d g 0 mod{params}"))
        .collect::<Vec<_>>()
        .join("\n");
    format!("{bias}\n{devices}\n.model mod {model}\n.op")
}

fn assert_fet_close(label: &str, probe: &str, got: f64, want: f64, rel: f64) {
    let diff = (got - want).abs();
    assert!(
        diff <= rel * want.abs(),
        "{label} {probe}: got {got:.15e}, want {want:.15e} (rel {:.3e})",
        diff / want.abs()
    );
}

#[test]
fn fet_junction_gmin_scales_once_with_m() {
    // Analytical / ngspice 47 references for pinched-off devices.
    let fixed_gate_cases = [
        (
            "statz",
            STATZ,
            " m=10",
            [1.500019999997907e-10, -1.00000999999977e-10],
        ),
        (
            "statz",
            STATZ,
            " area=2 m=10",
            [1.500039999995813e-10, -1.00001999999953e-10],
        ),
        (
            "statz",
            STATZ,
            " m=2.5",
            [3.750049999994767e-11, -2.50002499999942e-11],
        ),
        (
            "statz",
            STATZ,
            " m=0.5",
            [7.500099999989534e-12, -5.00004999999884e-12],
        ),
        (
            "jfet2",
            JFET2,
            " m=10",
            [1.500_02e-10, -1.00001000000000e-10],
        ),
        (
            "jfet2",
            JFET2,
            " area=2 m=10",
            [1.500_04e-10, -1.00002000000000e-10],
        ),
        (
            "jfet2",
            JFET2,
            " m=2.5",
            [3.750_05e-11, -2.50002500000000e-11],
        ),
        (
            "mesa l2",
            MESA[0].1,
            " m=2.5",
            [3.750000291632423e-11, -2.50000014581621e-11],
        ),
    ];
    let high_z_cases = [
        (
            "statz",
            STATZ,
            " m=10",
            [-3.74998333333730, 1.250016666662702e-10],
        ),
        (
            "jfet2",
            JFET2,
            " m=10",
            [-3.74998333333333, 1.250016666666666e-10],
        ),
    ];
    let mesa_fixed = MESA.map(|(name, model)| {
        (
            name,
            model,
            " m=10",
            [1.500000116652969e-10, -1.00000005832648e-10],
        )
    });
    let mesa_high_z = MESA.map(|(name, model)| {
        (
            name,
            model,
            " m=10",
            [-3.74999990278919, 1.250000097210808e-10],
        )
    });

    for (gate, bias, probes, cases) in [
        (
            "fixed gate",
            FIXED_GATE,
            CURRENTS,
            [&fixed_gate_cases[..], &mesa_fixed[..]],
        ),
        (
            "high-Z gate",
            HIGH_Z_GATE,
            HIGH_Z_PROBES,
            [&high_z_cases[..], &mesa_high_z[..]],
        ),
    ] {
        for &(name, model, params, expected) in cases.into_iter().flatten() {
            let body = fet_deck(model, bias, 1, params);
            let label = format!("{name}{params} ({gate})");
            for (probe, want) in probes.into_iter().zip(expected) {
                assert_fet_close(&label, probe, last(&body, probe).unwrap(), want, 1e-6);
            }
        }
    }
}

fn check_parallel_fets(
    label: &str,
    model: (&str, &str),
    bias: &str,
    (count, params): (usize, &str),
    (unit_count, unit_params): (usize, &str),
    probes: &[&str],
) {
    let multiplied = fet_deck(model, bias, count, params);
    let units = fet_deck(model, bias, unit_count, unit_params);
    for &probe in probes {
        assert_fet_close(
            label,
            probe,
            last(&multiplied, probe).unwrap(),
            last(&units, probe).unwrap(),
            1e-10,
        );
    }
}

#[test]
fn fet_multiplicity_matches_parallel_devices() {
    for (name, model) in [("statz", STATZ), ("jfet2", JFET2)].into_iter().chain(MESA) {
        for (label, bias, multiplied, units, probes) in [
            (
                "parallel m=10",
                FIXED_GATE,
                (1, " m=10"),
                (10, ""),
                &CURRENTS[..],
            ),
            (
                "hi-z parallel m=10",
                HIGH_Z_GATE,
                (1, " m=10"),
                (10, ""),
                &HIGH_Z_PROBES,
            ),
            (
                "2x m=2.5 vs 5x m=1",
                FIXED_GATE,
                (2, " m=2.5"),
                (5, ""),
                &["i(vg)"],
            ),
        ] {
            check_parallel_fets(
                &format!("{name} {label}"),
                model,
                bias,
                multiplied,
                units,
                probes,
            );
        }
    }

    for (name, model) in [("statz", STATZ), ("jfet2", JFET2)] {
        check_parallel_fets(
            &format!("{name} area=2 parallel m=10"),
            model,
            FIXED_GATE,
            (1, " area=2 m=10"),
            (10, " area=2"),
            &["i(vg)"],
        );
    }

    // Series resistors exercise the active Statz iteration path.
    check_parallel_fets(
        "statz active parallel m=10",
        ("Z", "NMF LEVEL=1 VTO=-2 BETA=1m IS=1e-16 RD=10 RS=10"),
        "Vdd d 0 2\nVg g 0 -0.5",
        (1, " m=10"),
        (10, ""),
        &CURRENTS,
    );
}

// The larger series resistance keeps the reverse reference well conditioned.
const SERIES_DIODE: &str = "Rlead source diode 470\n\
    Dtest diode 0 dmod m=3\n\
    .model dmod d(is=1e-14 n=1.7 rs=5k)\n\
    .options gmin=4e-11\n\
    .temp 55";

fn check_diode_dc(body: &str, probe: &str, expected: &[f64]) {
    let deck = format!("Standalone diode DC\n{body}\n.end\n");
    for limits in [Limits::Bounded, Limits::Unbounded] {
        let (plots, _) = run_with(&deck, &AtomicBool::new(false), limits).unwrap();
        let trace = plots[0].traces.iter().find(|t| t.name == probe).unwrap();
        assert_eq!(trace.values.len(), expected.len());
        for (point, (&got, &want)) in trace.values.iter().zip(expected).enumerate() {
            assert!(
                (got - want).abs() <= 1e-6 * want.abs() + 1e-12,
                "{limits:?} {probe} point {point}: {got:e}, ngspice {want:e}"
            );
        }
    }
}

#[test]
fn diode_reverse_dc_uses_one_gmin_behind_series_resistance() {
    let body = format!(
        "Itest source 0 0\n{SERIES_DIODE}\n\
         .options reltol=1e-8 abstol=1e-18 vntol=1e-9\n\
         .save v(diode)\n.dc Itest 100p 30p -10p"
    );
    check_diode_dc(
        &body,
        "v(diode)",
        &[
            -2.492_433_780_403_570,
            -2.242_433_786_858_508,
            -1.992_433_819_013_187,
            -1.742_433_875_775_091,
            -1.492_433_984_018_464,
            -1.242_434_220_547_426,
            -0.992_434_769_804_135_6,
            -0.742_436_357_432_320_5,
        ],
    );
}

#[test]
fn diode_forward_dc_scales_current_by_area_and_m() {
    check_diode_dc(
        "Vtest diode 0 0\nDarea diode 0 dmod area=2 m=2.5\n\
         .model dmod d(is=1e-12 rs=5)\n.options gmin=1u reltol=1e-8 abstol=1e-18 vntol=1e-9\n\
         .save i(vtest)\n.dc Vtest 0 0.5 0.1",
        "i(vtest)",
        &[
            0.,
            -1.002_337_113_586_993e-7,
            -2.114_009_793_607_874e-7,
            -8.447_690_496_016_236e-7,
            -2.639_409_212_612_520e-5,
            -1.187_539_543_397_453e-3,
        ],
    );
}

#[test]
fn diode_ac_uses_one_gmin_and_scales_depletion_capacitance() {
    let body = "Itest 0 diode dc -1u ac 1u\nDtest diode 0 dmod area=2 m=2.5\n\
                .model dmod d(is=1e-30 cjo=2p)\n.options gmin=1u\n\
                .save v(diode)\n.ac lin 1 10k 10k";
    let (re, im) = (0.835_148_327_772_986_3_f64, -0.371_046_625_629_409_2_f64);
    let mag = last(body, "v(diode)").unwrap();
    let phase = last(body, "phase(v(diode))").unwrap();
    assert!((mag - re.hypot(im)).abs() < 1e-6, "AC magnitude {mag}");
    assert!(
        (phase - im.atan2(re).to_degrees()).abs() < 1e-6,
        "AC phase {phase}"
    );
}

#[test]
fn diode_transient_starts_at_the_reverse_operating_point() {
    let deck = format!(
        "Diode startup\nItest source 0 100p\n{SERIES_DIODE}\n\
         .save v(diode)\n.tran 1n 5n\n.end\n"
    );
    let (plots, _) = run(&deck, &AtomicBool::new(false)).unwrap();
    let plot = &plots[0];
    assert_eq!(plot.x[0], 0.);
    let trace = plot.traces.iter().find(|t| t.name == "v(diode)").unwrap();
    let initial = trace.values[0];
    assert!(
        (initial + 2.492_433_780_404_300).abs() < 1e-6,
        "initial diode voltage {initial}"
    );
    assert!(trace.values.iter().all(|v| (v - initial).abs() < 1e-6));
}

#[test]
fn diode_zero_m_keeps_the_junction_inactive() {
    let body = |m| {
        format!(
            "Vtest in 0 1\nRload in out 1meg\nDtest out 0 dmod m={m}\n\
         .model dmod d(is=1e-30)\n.options gmin=1u\n.op"
        )
    };
    let inactive = last(&body("0"), "v(out)").unwrap();
    assert!((inactive - 1.).abs() < 1e-12, "m=0 voltage {inactive}");
    let tiny = last(&body("1e-200"), "v(out)").unwrap();
    assert!((tiny - 0.5).abs() < 1e-12, "m=1e-200 voltage {tiny}");
}
