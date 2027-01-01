//! The Newton iteration of ngspice 47 for HICUM/L2 transistors: its start in
//! each time step, its junction limits and its end. The accepted time points
//! depend on all three. Every expected value was read from ngspice 47.
use std::sync::atomic::AtomicBool;
use tokito_spice::{run, Plot};

/// A deck, the nodes compared, the number of time points, and some of them.
type Case = (
    &'static str,
    &'static [&'static str],
    usize,
    &'static [(usize, f64, &'static [f64])],
);

const TRANSIENTS: &[Case] = &[
("coarse amplifier\n\
vcc 2 0 2.5\n\
vin 1 0 pulse(0 50m 20p 5p 5p 4n 8n)\n\
rs 1 in 50\n\
c1 in b 100p\n\
r1 2 c 180\n\
r2 c b 5k\n\
q1 c b 0 0 hx\n\
c2 c out 10p\n\
r3 out 0 1k\n\
.model hx npn(level=8 flcomp=2.4 c10=9e-30 qp0=90f ibeis=2e-19 mbei=1.01 ireis=3e-16 mrei=2 ibeps=1e-19 mbep=1.02 ibcis=1e-17 mbci=1.01 ibcxs=1e-17 cjei0=20f vdei=.9 zei=.4 ajei=2 cjep0=8f vdep=.9 zep=.4 ajep=2 cjci0=5f vdci=.7 zci=.4 vptci=5 cjcx0=6f vdcx=.7 zcx=.4 vptcx=5 fbcpar=.3 cbepar=5f cbcpar=4f t0=.4p dt0h=.05p tbvl=.03p tef0=.1p gtfe=1.5 thcs=8p ahc=.1 rci0=30 vlim=.6 vpt=3 vces=.1 rbi0=25 rbx=12 re=4 rcx=10 tr=5p fgeo=.7 fcrbi=.1 itss=1e-17 msf=1.05 iscs=1e-17 msc=1.02 cjs0=15f vds=.6 zs=.35 vpts=8 rsu=50 csu=5f)\n\
.tran 100p 40n\n\
.end\n",
&["v(c)", "v(b)", "v(out)"],544,&[(90,5.603005618778601e-09,&[1.054637049520484, 0.8654186528779629, 0.2392585632475898]),(181,1.217308279323825e-08,&[1.120230073274076, 0.8616109312338153, 0.4028283112682215]),(272,1.9779042117645e-08,&[0.4523794155114325, 0.8988200306327256, -0.2695777335417873]),(362,2.607875751417135e-08,&[0.4668387206709146, 0.8980197945165123, -0.3261803882572603]),(452,3.237862536400597e-08,&[0.4959644899304013, 0.8968181268302825, -0.3879854193734499]),(543,4e-08,&[1.254460176060261, 0.8554601280449858, 0.3286704151665006])]),
("heated amplifier\n\
vcc 2 0 2.5\n\
vin 1 0 pulse(0 50m 20p 5p 5p 4n 8n)\n\
rs 1 in 50\n\
c1 in b 100p\n\
r1 2 c 180\n\
r2 c b 5k\n\
q1 c b 0 0 hx\n\
c2 c out 10p\n\
r3 out 0 1k\n\
.model hx npn(level=8 flcomp=2.4 c10=9e-30 qp0=90f ibeis=2e-19 mbei=1.01 ireis=3e-16 mrei=2 ibeps=1e-19 mbep=1.02 ibcis=1e-17 mbci=1.01 ibcxs=1e-17 cjei0=20f vdei=.9 zei=.4 ajei=2 cjep0=8f vdep=.9 zep=.4 ajep=2 cjci0=5f vdci=.7 zci=.4 vptci=5 cjcx0=6f vdcx=.7 zcx=.4 vptcx=5 fbcpar=.3 cbepar=5f cbcpar=4f t0=.4p dt0h=.05p tbvl=.03p tef0=.1p gtfe=1.5 thcs=8p ahc=.1 rci0=30 vlim=.6 vpt=3 vces=.1 rbi0=25 rbx=12 re=4 rcx=10 tr=5p fgeo=.7 fcrbi=.1 itss=1e-17 msf=1.05 iscs=1e-17 msc=1.02 cjs0=15f vds=.6 zs=.35 vpts=8 rsu=0 csu=5f flsh=1 rth=800 cth=1p)\n\
.tran 100p 40n\n\
.end\n",
&["v(c)", "v(b)", "v(out)"],544,&[(90,5.607293833495785e-09,&[1.049392050972488, 0.8583837070655035, 0.2255268858245456]),(181,1.213953167247107e-08,&[1.110263774070301, 0.8562394803978154, 0.3824983056759288]),(272,1.978316952840214e-08,&[0.4782255821433587, 0.8926571050835496, -0.2528349033372725]),(362,2.608132708228355e-08,&[0.4878103455708849, 0.8918384365252712, -0.3089908980946004]),(452,3.238075810868511e-08,&[0.4897307066695193, 0.8904144570218376, -0.3935080315191297]),(543,4e-08,&[1.224967671652915, 0.8487345958254159, 0.3021942334715764])]),
("amplifier from uic\n\
vcc 2 0 2.5\n\
vin 1 0 pulse(0 50m 20p 5p 5p 4n 8n)\n\
rs 1 in 50\n\
c1 in b 100p\n\
r1 2 c 180\n\
r2 c b 5k\n\
q1 c b 0 0 hx\n\
c2 c out 10p\n\
r3 out 0 1k\n\
.model hx npn(level=8 flcomp=2.4 c10=9e-30 qp0=90f ibeis=2e-19 mbei=1.01 ireis=3e-16 mrei=2 ibeps=1e-19 mbep=1.02 ibcis=1e-17 mbci=1.01 ibcxs=1e-17 cjei0=20f vdei=.9 zei=.4 ajei=2 cjep0=8f vdep=.9 zep=.4 ajep=2 cjci0=5f vdci=.7 zci=.4 vptci=5 cjcx0=6f vdcx=.7 zcx=.4 vptcx=5 fbcpar=.3 cbepar=5f cbcpar=4f t0=.4p dt0h=.05p tbvl=.03p tef0=.1p gtfe=1.5 thcs=8p ahc=.1 rci0=30 vlim=.6 vpt=3 vces=.1 rbi0=25 rbx=12 re=4 rcx=10 tr=5p fgeo=.7 fcrbi=.1 itss=1e-17 msf=1.05 iscs=1e-17 msc=1.02 cjs0=15f vds=.6 zs=.35 vpts=8 rsu=50 csu=5f)\n\
.tran 100p 40n uic\n\
.end\n",
&["v(c)", "v(b)", "v(out)"],533,&[(89,5.394318816774467e-09,&[2.188840011789394, 0.04390268609141312, 1.299313730725182]),(177,1.204085e-08,&[2.286483315143633, 0.07362990610032619, 0.7368316527622161]),(266,1.94879922079206e-08,&[2.350252298772268, 0.1559065381035028, 0.3930169709864069]),(355,2.598681527362539e-08,&[2.380117562856932, 0.1848207506692473, 0.2269328146926481]),(443,3.238563869143719e-08,&[2.397522410103983, 0.2131090814351634, 0.1326511347507648]),(532,4e-08,&[2.407979993703699, 0.1968884362834889, 0.06900567005245373])]),
("amplifier with a multiplier\n\
vcc 2 0 2.5\n\
vin 1 0 pulse(0 50m 20p 5p 5p .4n .8n)\n\
rs 1 in 50\n\
c1 in b 100p\n\
r1 2 c 180\n\
r2 c b 5k\n\
q1 c b 0 0 hx m=3\n\
c2 c out 10p\n\
r3 out 0 1k\n\
.model hx npn(level=8 flcomp=2.4 c10=9e-30 qp0=90f ibeis=2e-19 mbei=1.01 ireis=3e-16 mrei=2 ibeps=1e-19 mbep=1.02 ibcis=1e-17 mbci=1.01 ibcxs=1e-17 cjei0=20f vdei=.9 zei=.4 ajei=2 cjep0=8f vdep=.9 zep=.4 ajep=2 cjci0=5f vdci=.7 zci=.4 vptci=5 cjcx0=6f vdcx=.7 zcx=.4 vptcx=5 fbcpar=.3 cbepar=5f cbcpar=4f t0=.4p dt0h=.05p tbvl=.03p tef0=.1p gtfe=1.5 thcs=8p ahc=.1 rci0=30 vlim=.6 vpt=3 vces=.1 rbi0=25 rbx=12 re=4 rcx=10 tr=5p fgeo=.7 fcrbi=.1 itss=1e-17 msf=1.05 iscs=1e-17 msc=1.02 cjs0=15f vds=.6 zs=.35 vpts=8 rsu=50 csu=5f)\n\
.tran 2p 2n\n\
.end\n",
&["v(c)", "v(b)", "v(out)"],1038,&[(173,3.199999999999995e-10,&[0.1887744508934297, 0.8463770311621878, -0.7223099866511666]),(346,6.549999999999993e-10,&[0.5738044482413186, 0.8271140396558944, -0.3153899904332423]),(518,9.859999999999995e-10,&[0.2318953329064103, 0.8436242856221093, -0.6474903719762296]),(691,1.321e-09,&[0.2310997451238034, 0.8344993183364355, -0.6258160851654182]),(864,1.654e-09,&[0.5704728253597005, 0.8346319338000394, -0.2791800860676664]),(1037,2e-09,&[0.1769571074495061, 0.8463565947656085, -0.6520911272666525])]),
("saturating switch\n\
vcc 2 0 2.5\n\
vin 1 0 pulse(-1 1.1 100p 20p 20p 1n 3n)\n\
rs 1 b 200\n\
r1 2 c 1k\n\
q1 c b 0 0 hx\n\
cl c 0 50f\n\
.model hx npn(level=8 flcomp=2.4 c10=9e-30 qp0=90f ibeis=2e-19 mbei=1.01 ireis=3e-16 mrei=2 ibeps=1e-19 mbep=1.02 ibcis=1e-17 mbci=1.01 ibcxs=1e-17 cjei0=20f vdei=.9 zei=.4 ajei=2 cjep0=8f vdep=.9 zep=.4 ajep=2 cjci0=5f vdci=.7 zci=.4 vptci=5 cjcx0=6f vdcx=.7 zcx=.4 vptcx=5 fbcpar=.3 cbepar=5f cbcpar=4f t0=.4p dt0h=.05p tbvl=.03p tef0=.1p gtfe=1.5 thcs=8p ahc=.1 rci0=30 vlim=.6 vpt=3 vces=.1 rbi0=25 rbx=12 re=4 rcx=10 tr=5p fgeo=.7 fcrbi=.1 itss=1e-17 msf=1.05 iscs=1e-17 msc=1.02 cjs0=15f vds=.6 zs=.35 vpts=8 rsu=50 csu=5f)\n\
.tran 20p 8n\n\
.end\n",
&["v(c)", "v(b)"],477,&[(79,1.133e-09,&[0.03351202861331355, 0.6873504046455847]),(159,2.586182951077097e-09,&[2.499988288490857, -0.9998638400557993]),(238,3.908339848404263e-09,&[0.05993757488363968, 0.8706353908690464]),(317,5.286182951078997e-09,&[2.500014466212155, -1.00014702235676]),(397,6.628339848404266e-09,&[0.05992397253354871, 0.8706265490950502]),(476,8e-09,&[2.50000829071451, -1.000159401740683])]),
("switch with full self heating\n\
vcc 2 0 2.5\n\
vin 1 0 pulse(-1 1.1 100p 20p 20p 1n 3n)\n\
rs 1 b 200\n\
r1 2 c 300\n\
q1 c b 0 0 hx\n\
cl c 0 50f\n\
.model hx npn(level=8 flcomp=2.4 c10=9e-30 qp0=90f ibeis=2e-19 mbei=1.01 ireis=3e-16 mrei=2 ibeps=1e-19 mbep=1.02 ibcis=1e-17 mbci=1.01 ibcxs=1e-17 cjei0=20f vdei=.9 zei=.4 ajei=2 cjep0=8f vdep=.9 zep=.4 ajep=2 cjci0=5f vdci=.7 zci=.4 vptci=5 cjcx0=6f vdcx=.7 zcx=.4 vptcx=5 fbcpar=.3 cbepar=5f cbcpar=4f t0=.4p dt0h=.05p tbvl=.03p tef0=.1p gtfe=1.5 thcs=8p ahc=.1 rci0=30 vlim=.6 vpt=3 vces=.1 rbi0=25 rbx=12 re=0 rcx=10 tr=5p fgeo=.7 fcrbi=.1 itss=1e-17 msf=1.05 iscs=1e-17 msc=1.02 cjs0=15f vds=.6 zs=.35 vpts=8 rsu=50 csu=5f flsh=2 rth=800 cth=1p)\n\
.tran 20p 8n\n\
.end\n",
&["v(c)", "v(b)"],483,&[(80,1.14e-09,&[0.174819078839742, 0.6206894843904655]),(161,2.595021025544067e-09,&[2.499950136119499, -0.999542004056457]),(241,3.923489962580098e-09,&[0.1233223209446564, 0.8756283950771391]),(321,5.295003771555178e-09,&[2.500067259674665, -1.000488668686461]),(402,6.643489702516984e-09,&[0.1232474253594895, 0.8758490439288045]),(482,8e-09,&[2.500082556833743, -1.000514271432901])]),
("delayed heated switch\n\
vcc 2 0 2.5\n\
vin 1 0 pulse(-1 1.1 100p 20p 20p 1n 3n)\n\
rs 1 b 200\n\
r1 2 c 1k\n\
q1 c b 0 0 hx\n\
cl c 0 50f\n\
.model hx npn(level=8 flcomp=2.4 c10=9e-30 qp0=90f ibeis=2e-19 mbei=1.01 ireis=3e-16 mrei=2 ibeps=1e-19 mbep=1.02 ibcis=1e-17 mbci=1.01 ibcxs=1e-17 cjei0=20f vdei=.9 zei=.4 ajei=2 cjep0=8f vdep=.9 zep=.4 ajep=2 cjci0=5f vdci=.7 zci=.4 vptci=5 cjcx0=6f vdcx=.7 zcx=.4 vptcx=5 fbcpar=.3 cbepar=5f cbcpar=4f t0=.4p dt0h=.05p tbvl=.03p tef0=.1p gtfe=1.5 thcs=8p ahc=.1 rci0=30 vlim=.6 vpt=3 vces=.1 rbi0=25 rbx=12 re=4 rcx=10 tr=5p fgeo=.7 fcrbi=.1 itss=1e-17 msf=1.05 iscs=1e-17 msc=1.02 cjs0=15f vds=.6 zs=.35 vpts=8 rsu=50 csu=5f flnqs=1 alit=.3 alqf=.2 flsh=1 rth=800 cth=1p)\n\
.tran 20p 8n\n\
.end\n",
&["v(c)", "v(b)"],474,&[(79,1.14e-09,&[-0.006176792531249396, 0.4327280584250984]),(158,2.595984996065006e-09,&[2.500004722385726, -1.00010014101773]),(236,3.92749005162624e-09,&[0.05996617241101534, 0.8706875972727798]),(315,5.295987086785145e-09,&[2.499995133614753, -0.9998877984054174]),(394,6.647490520253046e-09,&[0.05995896162120878, 0.8707252347789076]),(473,8e-09,&[2.499983966445103, -0.9998759919908752])]),
("heated breakdown\n\
vcc 2 0 8\n\
vin 1 0 pulse(.5 .9 100p 20p 20p 1n 3n)\n\
rs 1 b 2k\n\
r1 2 c 1k\n\
q1 c b 0 0 hx\n\
cl c 0 50f\n\
.model hx npn(level=8 flcomp=2.4 c10=9e-30 qp0=90f ibeis=2e-19 mbei=1.01 ireis=3e-16 mrei=2 ibeps=1e-19 mbep=1.02 ibcis=1e-17 mbci=1.01 ibcxs=1e-17 cjei0=20f vdei=.9 zei=.4 ajei=2 cjep0=8f vdep=.9 zep=.4 ajep=2 cjci0=5f vdci=.7 zci=.4 vptci=5 cjcx0=6f vdcx=.7 zcx=.4 vptcx=5 fbcpar=.3 cbepar=5f cbcpar=4f t0=.4p dt0h=.05p tbvl=.03p tef0=.1p gtfe=1.5 thcs=8p ahc=.1 rci0=30 vlim=.6 vpt=3 vces=.1 rbi0=25 rbx=12 re=4 rcx=10 tr=5p fgeo=.7 fcrbi=.1 itss=1e-17 msf=1.05 iscs=1e-17 msc=1.02 cjs0=15f vds=.6 zs=.35 vpts=8 rsu=50 csu=5f favl=15 qavl=30f flsh=1 rth=800 cth=1p)\n\
.tran 20p 8n\n\
.end\n",
&["v(c)", "v(b)"],444,&[(74,1.1414e-09,&[0.7196909064915138, 0.847130303045052]),(148,2.580999999999995e-09,&[1.367139196448083, 0.8399669693220356]),(222,3.941000000000002e-09,&[0.6692452692631086, 0.8560576290618664]),(295,5.28100000000002e-09,&[1.367169150089322, 0.8402316614080075]),(369,6.64100000000001e-09,&[0.7268108369196299, 0.8547176714506634]),(443,8e-09,&[1.367207802332803, 0.8405725229324973])]),
("tunnelling switch\n\
vcc 2 0 2.5\n\
vin 1 0 pulse(-3 1 100p 20p 20p 1n 3n)\n\
rs 1 b 200\n\
r1 2 c 1k\n\
q1 c b 0 0 hx\n\
cl c 0 50f\n\
.model hx npn(level=8 flcomp=2.4 c10=9e-30 qp0=90f ibeis=2e-19 mbei=1.01 ireis=3e-16 mrei=2 ibeps=1e-19 mbep=1.02 ibcis=1e-17 mbci=1.01 ibcxs=1e-17 cjei0=20f vdei=.9 zei=.4 ajei=2 cjep0=8f vdep=.9 zep=.4 ajep=2 cjci0=5f vdci=.7 zci=.4 vptci=5 cjcx0=6f vdcx=.7 zcx=.4 vptcx=5 fbcpar=.3 cbepar=5f cbcpar=4f t0=.4p dt0h=.05p tbvl=.03p tef0=.1p gtfe=1.5 thcs=8p ahc=.1 rci0=30 vlim=.6 vpt=3 vces=.1 rbi0=25 rbx=12 re=4 rcx=10 tr=5p fgeo=.7 fcrbi=.1 itss=1e-17 msf=1.05 iscs=1e-17 msc=1.02 cjs0=15f vds=.6 zs=.35 vpts=8 rsu=50 csu=5f ibets=1e-3 abet=10 tunode=1)\n\
.tran 20p 8n\n\
.end\n",
&["v(c)", "v(b)"],477,&[(79,1.137710763070631e-09,&[-0.05406680557330391, -0.6263314056434002]),(159,2.597039228670047e-09,&[2.499976921813857, -2.975287296387123]),(238,3.979957519989804e-09,&[0.06185888870938035, 0.8549681049546042]),(317,5.297039229204301e-09,&[2.500029694999464, -2.975506486407972]),(397,6.69995751998981e-09,&[0.06177117299300998, 0.8549580854603298]),(476,8e-09,&[2.500028397443032, -2.975510786241983])]),
("barrier switch\n\
vcc 2 0 2.5\n\
vin 1 0 pulse(-1 1.1 100p 20p 20p 1n 3n)\n\
rs 1 b 100\n\
r1 2 c 100\n\
q1 c b 0 0 hx\n\
cl c 0 50f\n\
.model hx npn(level=8 flcomp=2.4 c10=9e-30 qp0=90f ibeis=2e-19 mbei=1.01 ireis=3e-16 mrei=2 ibeps=1e-19 mbep=1.02 ibcis=1e-17 mbci=1.01 ibcxs=1e-17 cjei0=20f vdei=.9 zei=.4 ajei=2 cjep0=8f vdep=.9 zep=.4 ajep=2 cjci0=5f vdci=.7 zci=.4 vptci=5 cjcx0=6f vdcx=.7 zcx=.4 vptcx=5 fbcpar=.3 cbepar=5f cbcpar=4f t0=.4p dt0h=.05p tbvl=.03p tef0=.1p gtfe=1.5 thcs=8p ahc=.1 rci0=30 vlim=.6 vpt=3 vces=.1 rbi0=25 rbx=12 re=4 rcx=10 tr=5p fgeo=.7 fcrbi=.1 itss=1e-17 msf=1.05 iscs=1e-17 msc=1.02 cjs0=15f vds=.6 zs=.35 vpts=8 rsu=50 csu=5f vcbar=.05 icbar=.01 acbar=.02)\n\
.tran 20p 8n\n\
.end\n",
&["v(c)", "v(b)"],474,&[(79,1.1442e-09,&[0.4389824848320268, 0.6330745022414609]),(158,2.586206245765423e-09,&[2.50015722616319, -0.9992786872651785]),(236,3.953276725972828e-09,&[0.4039132439429098, 1.006246756213077]),(315,5.28620625367431e-09,&[2.49978901333085, -1.000751323803157]),(394,6.673276725972921e-09,&[0.4299612687039061, 1.003219098329358]),(473,8e-09,&[2.499732756875275, -1.000706356721704])]),
];

fn sim(deck: &str) -> Plot {
    let mut plots = run(deck, &AtomicBool::new(false)).unwrap().0;
    plots.swap_remove(0)
}

fn signal<'a>(plot: &'a Plot, name: &str) -> &'a [f64] {
    let trace = plot.traces.iter().find(|t| t.name == name);
    &trace.unwrap_or_else(|| panic!("missing {name}")).values
}

#[test]
fn transients_take_the_steps_of_ngspice() {
    let mut wrong = Vec::new();
    for (deck, nodes, count, points) in TRANSIENTS {
        let title = deck.lines().next().unwrap();
        let plot = sim(deck);
        if plot.x.len() != *count {
            wrong.push(format!("{title}: {} points, not {count}", plot.x.len()));
            continue;
        }
        for (at, time, values) in *points {
            if (plot.x[*at] / time - 1.).abs() > 1e-8 {
                wrong.push(format!("{title}: time {at} {} {time}", plot.x[*at]));
            }
            for (node, want) in nodes.iter().zip(*values) {
                let got = signal(&plot, node)[*at];
                if (got - want).abs() > 1e-7 {
                    wrong.push(format!("{title}: {node} {at} {got} {want}"));
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

const HEATED: &str = ".model hx npn(level=8 flcomp=2.4 c10=9e-30 qp0=90f ibeis=2e-19 mbei=1.01 ireis=3e-16 mrei=2 ibeps=1e-19 mbep=1.02 ibcis=1e-17 mbci=1.01 ibcxs=1e-17 cjei0=20f vdei=.9 zei=.4 ajei=2 cjep0=8f vdep=.9 zep=.4 ajep=2 cjci0=5f vdci=.7 zci=.4 vptci=5 cjcx0=6f vdcx=.7 zcx=.4 vptcx=5 fbcpar=.3 cbepar=5f cbcpar=4f t0=.4p dt0h=.05p tbvl=.03p tef0=.1p gtfe=1.5 thcs=8p ahc=.1 rci0=30 vlim=.6 vpt=3 vces=.1 rbi0=25 rbx=12 re=4 rcx=10 tr=5p fgeo=.7 fcrbi=.1 itss=1e-17 msf=1.05 iscs=1e-17 msc=1.02 cjs0=15f vds=.6 zs=.35 vpts=8 rsu=50 csu=5f flsh=1 rth=800 cth=1p)";

#[test]
fn a_transistor_that_starts_off_reaches_the_point_of_ngspice() {
    let plot = sim(&format!(
        "transistor that starts off\nvcc 2 0 2.5\nr1 2 c 180\nr2 c b 5k\n         q1 c b 0 0 hx off\n{HEATED}\n.op\n.end\n"
    ));
    for (name, want) in [
        ("v(c)", 0.9741779380748271),
        ("v(b)", 0.8627274529514083),
        ("v(q1#dt)", 5.78778635961126),
    ] {
        let got = signal(&plot, name)[0];
        assert!((got - want).abs() < 1e-8, "{name}: {got} {want}");
    }
}

/// A start with `uic`: a title, cards, the model, the nodes compared and points.
type Cold = (
    &'static str,
    &'static str,
    &'static str,
    &'static [&'static str],
    &'static [(usize, f64, &'static [f64])],
);

const COLD: &[Cold] = &[
    (
        "outer base overlap",
        ".ic v(b)=0.5\nq1 c b 0 0 hx",
        "cbepar=10p fbepar=1 rbx=10",
        &["v(c)", "v(b)"],
        &[
            (
                0,
                1.0000000000000002e-12,
                &[-1.235401647406068e-05, 6.356470458488496e-08],
            ),
            (
                1,
                2.0000000000000004e-12,
                &[-4.2543961501189706e-07, 2.5367335211371775e-09],
            ),
            (
                30,
                4.100000000000001e-09,
                &[-2.315755061851871e-16, 1.7762376135316968e-09],
            ),
            (60, 1e-08, &[-2.315978864859296e-16, 9.90367043986501e-10]),
        ],
    ),
    (
        "outer collector overlap",
        ".ic v(b)=0.5 v(c)=1\nq1 c b 0 0 hx",
        "cbcpar=10p fbcpar=0 rcx=10",
        &["v(c)", "v(b)"],
        &[
            (
                0,
                1.0000000000000002e-12,
                &[-0.24863298479385357, 0.2488557999429224],
            ),
            (
                1,
                2.0000000000000004e-12,
                &[-0.2487191777061204, 0.24874386823427164],
            ),
            (
                30,
                4.100000000000001e-09,
                &[-0.20285312369080719, 0.20285382440647703],
            ),
            (60, 1e-08, &[-0.1512522221249131, 0.15125223481578473]),
        ],
    ),
    (
        "outer collector junction",
        ".ic v(b)=0.3 v(c)=1\nq1 c b 0 0 hx",
        "cjcx0=10p fbcpar=0 rcx=10",
        &["v(c)", "v(b)"],
        &[
            (
                0,
                1.0000000000000002e-12,
                &[-0.14924594089088886, 0.14924968968906902],
            ),
            (
                1,
                2.0000000000000004e-12,
                &[-0.1492485593531476, 0.1492351374699964],
            ),
            (
                30,
                4.100000000000001e-09,
                &[-0.12639875921048793, 0.12639876102727485],
            ),
            (60, 1e-08, &[-0.09838444541688303, 0.09838444561452404]),
        ],
    ),
    (
        "substrate network",
        ".ic v(s)=0.5 v(c)=1\nr3 s 0 1k\nq1 c b 0 s hx",
        "rsu=10 csu=10p cjs0=1p",
        &["v(c)", "v(b)", "v(s)"],
        &[
            (
                0,
                1.0000000000000002e-12,
                &[
                    -0.4973565013272085,
                    -5.107285918202662e-05,
                    0.49742994397600254,
                ],
            ),
            (
                1,
                2.0000000000000004e-12,
                &[
                    -0.49479159323345445,
                    -2.0222310395636518e-05,
                    0.4948320933696205,
                ],
            ),
            (
                30,
                4.100000000000001e-09,
                &[
                    -0.05612854072269545,
                    4.1055738745719306e-10,
                    0.05612854031290952,
                ],
            ),
            (
                60,
                1e-08,
                &[
                    -0.003290463562122808,
                    2.8773818434862356e-11,
                    0.003290463533360831,
                ],
            ),
        ],
    ),
    (
        "base and emitter resistance",
        ".ic v(b)=0.5 v(e)=0.2\nr3 e 0 1k\nq1 c b e 0 hx",
        "cbepar=10p fbepar=1 rbx=10 re=5",
        &["v(c)", "v(b)", "v(e)"],
        &[
            (
                0,
                1.0000000000000002e-12,
                &[
                    -1.430188340971975e-05,
                    -0.0994903856443804,
                    0.09950468752790022,
                ],
            ),
            (
                1,
                2.0000000000000004e-12,
                &[
                    -4.981317081301474e-07,
                    -0.09949233880739244,
                    0.09949283693912454,
                ],
            ),
            (
                30,
                4.100000000000001e-09,
                &[
                    -8.6312323883774e-11,
                    -0.08114206771985007,
                    0.08114206780616301,
                ],
            ),
            (
                60,
                1e-08,
                &[
                    -6.373623977156563e-11,
                    -0.06050141987297996,
                    0.06050141993671944,
                ],
            ),
        ],
    ),
];

/// The idle transistor keeps its inner base near zero behind a huge resistance.
/// ngspice takes the step of that base for the outer base-collector current too,
/// so the transistor does not hold up the iteration. Otherwise the search falls
/// back to its conductance steps, which end between the states of the latch.
#[test]
fn an_idle_transistor_does_not_disturb_a_latch() {
    let plot = sim("latch beside an idle transistor
vb b 0 0.5
vcc 2 0 0.9
q1 0 b 0 0 idle off
r3 2 x 2k
r4 2 y 2k
q3 x y 0 0 hx
q4 y x 0 0 hx off
.model idle npn(level=8 flcomp=2.4 rbi0=1e14 ibcxs=1e-13 ibeis=1e-18 ibcis=1e-18)
.model hx npn(level=8 flcomp=2.4)
.op
.end
");
    // ngspice ends within its relative tolerance of 1e-3.
    for (name, want) in [
        ("v(x)", 0.055367647523393515),
        ("v(y)", 0.7589063718039931),
        ("i(vb)", -2.4856241397150052e-05),
    ] {
        let got = signal(&plot, name)[0];
        assert!((got / want - 1.).abs() < 1e-6, "{name}: {got} {want}");
    }
}

/// The private nodes start at zero, and with them the charges that no held
/// junction sets. The junctions themselves start from the outer nodes.
#[test]
fn a_start_with_uic_leaves_the_private_nodes_at_zero() {
    let mut wrong = Vec::new();
    for (title, cards, model, nodes, points) in COLD {
        let plot = sim(&format!(
            "{title}\nr1 c 0 1k\nr2 b 0 1k\n{cards}\n.model hx npn(level=8 {model})\n\
             .tran 1n 10n uic\n.end\n"
        ));
        if plot.x.len() != 61 {
            wrong.push(format!("{title}: {} points", plot.x.len()));
            continue;
        }
        for (at, time, values) in *points {
            if (plot.x[*at] / time - 1.).abs() > 1e-8 {
                wrong.push(format!("{title}: time {at} {} {time}", plot.x[*at]));
            }
            for (node, want) in nodes.iter().zip(*values) {
                let got = signal(&plot, node)[*at];
                if (got - want).abs() > 1e-10 {
                    wrong.push(format!("{title}: {node} {at} {got} {want}"));
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[test]
fn a_start_with_voltages_on_the_card_is_refused() {
    let deck = format!(
        "initial voltages\nvcc 2 0 2.5\nr1 2 c 180\nr2 c b 5k\n         q1 c b 0 0 hx ic=0.8,1\n{HEATED}\n.tran 2p 1n uic\n.end\n"
    );
    let error = run(&deck, &AtomicBool::new(false)).unwrap_err();
    assert!(error.contains("not supported with uic"), "{error}");
}

/// The reference has no working PNP, so that type keeps the plain iteration.
#[test]
fn a_pnp_mirrors_the_npn() {
    let at = |kind: &str, sign: &str| {
        let plot = sim(&format!(
            "mirror\nvcc 2 0 {sign}2.5\nr1 2 c 180\nr2 c b 5k\nq1 c b 0 0 hx\n{}\n.op\n.end\n",
            HEATED.replace("npn(", kind)
        ));
        signal(&plot, "v(c)")[0]
    };
    let (npn, pnp) = (at("npn(", ""), at("pnp(", "-"));
    assert!((npn + pnp).abs() < 1e-6, "{npn} {pnp}");
}

#[test]
fn gmin_is_independent_of_hicum_multiplicity_in_op_and_ac() {
    for analysis in [".op", ".ac lin 1 1 1"] {
        let plot = sim(&format!(
            "HICUM gmin with an elevated emitter\n\
             vc drive 0 1 ac 1\n\
             rc drive c 1k\n\
             vb b 0 0\n\
             ve e 0 0.4\n\
             q1 c b e hx m=3\n\
             .model hx npn(level=8 flcomp=2.4)\n\
             .options gmin=1e-4\n\
             {analysis}\n.end\n"
        ));
        // ngspice 47 gives 0.76923076923. The collector sees three 100 µS
        // shunts to ground: two base junctions and the implicit substrate.
        let got = signal(&plot, "v(c)")[0];
        assert!((got - 10. / 13.).abs() < 1e-8, "{analysis}: {got}");
    }
}
