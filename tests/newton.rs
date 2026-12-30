//! The Newton iteration of ngspice 47: its start in each time step, its device
//! limits and its end. The accepted time points depend on all three.
//! Every expected value was read from ngspice 47.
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
("TXL line\n\
v1 1 0 pulse(0 5 0 1.1n 0.1n 0.9n 200n)\n\
r1 1 2 50\n\
y1 2 0 4 0 yy\n\
r2 3 0 50\n\
d1 4 0 dm\n\
d2 0 5 dm\n\
r5 4 5 100\n\
.model yy txl r=1 l=0.6u g=0 c=1n length=0.04\n\
.model dm d\n\
.tran 0.2n 10n\n\
.end\n",
&["v(2)", "v(4)", "v(5)"],71,&[(12,8.560000000000001e-10,&[1.2797039530756633, -3.13579755276251e-12, -3.135797552327693e-12]),(23,2.0100000000000003e-09,&[1.584057870252326, 0.7726518903909777, 0.7726518903127125]),(35,3.1170000000000007e-09,&[-1.163338897509767, 0.1770472841234747, 0.17704728410477416]),(47,5.517000000000002e-09,&[-0.39569819347276913, -0.04054182480270614, -0.0405418247965366]),(58,7.717000000000004e-09,&[-0.1237759819850928, -0.04075987913794278, -0.04075987913003214]),(70,1e-08,&[-0.009492615849702972, -0.02226996232414637, -0.022269962320558823])]),
("lossless line\n\
v1 1 0 pulse(0 5 0 1.1n 0.1n 0.9n 200n)\n\
r1 1 2 50\n\
t1 2 0 4 0 z0=50 td=1n\n\
r2 3 0 50\n\
d1 4 0 dm\n\
d2 0 5 dm\n\
r5 4 5 100\n\
.model dm d\n\
.tran 0.2n 10n\n\
.end\n",
&["v(2)", "v(4)", "v(5)"],88,&[(14,1.1000000000000001e-09,&[2.5, 0.45454545448242634, 0.454545454419398]),(29,2.139e-09,&[0.2950411159328425, 0.7699052782643191, 0.7699052781863286]),(44,3.139e-09,&[-1.7300947217356815, -1.547335159986788e-29, -3.094670250597585e-29]),(58,4.246e-09,&[7.695850078663288e-50, -6.936560013226551e-17, -6.936560012269752e-17]),(72,7.006000000000002e-09,&[-6.934901978899378e-49, -9.530764776101598e-43, -1.9061784445587383e-42]),(87,1e-08,&[-1.1783120346367471e-77, -2.727826280659269e-81, -6.3649279880552635e-81])]),
("diode\n\
v1 1 0 sin(0 5 1k)\n\
r1 1 2 100\n\
d1 2 3 dm\n\
c1 3 0 10u\n\
r2 3 0 1k\n\
.model dm d(is=1e-14 rs=1 cjo=10p tt=10n bv=50)\n\
.tran 10u 3m\n\
.end\n",
&["v(2)", "v(3)"],310,&[(52,0.0004394400203646796,&[1.6596809262953247, 0.9849316151582131]),(103,0.0009459648862427168,&[-1.6649701047516583, 0.9372590977118561]),(154,0.001455964886242718,&[1.3655938813573794, 1.5882716211272498]),(206,0.001975964886242719,&[-0.75248754456905, 1.5077908142914793]),(258,0.0024959648862427205,&[0.12657603332799292, 1.966939143775269]),(309,0.003,&[0.0001753637637417801, 1.8702556166218014])]),
("jfet\n\
v1 1 0 pulse(0 -2 1u 10n 10n 2u 5u)\n\
vd 9 0 10\n\
r1 9 2 1k\n\
r2 1 3 1k\n\
j1 2 3 4 jj\n\
r3 4 0 100\n\
c3 4 0 1n\n\
.model jj njf(vto=-2 beta=1m lambda=0.01 rd=10 rs=10 cgs=5p cgd=2p)\n\
.tran 50n 12u\n\
.end\n",
&["v(2)", "v(3)", "v(4)"],311,&[(52,1.7358602335362862e-06,&[10.00082499804971, -1.999862345521129, 0.00017614525831115036]),(103,3.5493724748852533e-06,&[7.017755589496508, 4.358914222572785e-05, 0.29800887381414426]),(155,6.003e-06,&[7.273347452966872, -0.13396687367656973, 0.2970458712069646]),(207,8.013735641149795e-06,&[10.00488987829079, -1.714180710201666, 0.0009167494363497364]),(258,9.999372591333617e-06,&[7.018133149319254, -1.0793390342975218e-05, 0.2981791084229519]),(310,1.2e-05,&[10.000633742223124, -1.9998885022806812, 1.2354478989622851e-05])]),
("amplifier\n\
vcc 9 0 12\n\
v1 1 0 sin(0 50m 100k)\n\
c1 1 2 1u\n\
r1 9 2 47k\n\
r2 2 0 10k\n\
rc 9 3 2.2k\n\
re 4 0 470\n\
c2 4 0 100n\n\
q1 3 2 4 n\n\
c3 3 5 10n\n\
rl 5 0 10k\n\
.model n npn(is=1e-15 bf=100 cje=5p cjc=2p tf=0.3n rb=100 re=1 rc=10 vaf=80)\n\
.tran 0.2u 30u\n\
.end\n",
&["v(2)", "v(3)", "v(4)", "v(5)"],158,&[(26,3.855999999999998e-06,&[1.9456881757018505, 7.453808946485562, 1.2116408016671252, 0.9596476932709272]),(52,9.055999999999993e-06,&[1.8848975854566468, 6.21770512491982, 1.1404813170203336, -0.40344728575787236]),(78,1.4255999999999987e-05,&[1.935291386591845, 8.188688398355625, 1.2082156330406648, 1.6899560962188174]),(105,1.9656000000000016e-05,&[1.9021096582922579, 4.168511404273593, 1.1455320312981612, -2.4429771130756075]),(131,2.4856000000000055e-05,&[1.9172777530395069, 9.05184356837869, 1.2007548026482042, 2.5413180551338463]),(157,2.9999999999999997e-05,&[1.912818938519628, 3.1730276948960134, 1.1513345893436968, -3.4273047789925872])]),
("ring of level 1\n\
vdd 9 0 3\n\
.subckt inv a y v\n\
mp y a v v p w=10u l=1u as=10p ad=10p ps=10u pd=10u\n\
mn y a 0 0 n w=5u l=1u as=10p ad=10p ps=10u pd=10u\n\
.ends\n\
x1 1 2 9 inv\n\
x2 2 3 9 inv\n\
x3 3 1 9 inv\n\
c1 1 0 10f\n\
.model n nmos(level=1 vto=0.7 kp=100u tox=20n cgso=0.2n cgdo=0.2n cj=0.3m cjsw=0.3n gamma=0.4 lambda=0.02)\n\
.model p pmos(level=1 vto=-0.7 kp=40u tox=20n cgso=0.2n cgdo=0.2n cj=0.3m cjsw=0.3n gamma=0.4 lambda=0.02)\n\
.ic v(1)=0\n\
.tran 0.05n 20n\n\
.end\n",
&["v(1)", "v(2)", "v(3)"],429,&[(71,2.931367192909567e-09,&[2.223728157139527, 2.6332459471055922, 0.07585050425385267]),(143,6.2801893245856505e-09,&[0.1984265656397216, 2.7984436088010005, 0.755156773770951]),(214,9.597886497536664e-09,&[0.31665915806425665, 1.0816985823665861, 3.0131961830933114]),(285,1.296128255390152e-08,&[1.9985434822121406, 0.04531350268979488, 2.6296139481710292]),(357,1.6499272167047244e-08,&[0.9908493364467142, 0.13662418477590868, 2.823946391622531]),(428,2e-08,&[0.9570052793406003, 0.12736559886666476, 2.8168087784829314])]),
("ring of level 2\n\
vdd 9 0 3\n\
.subckt inv a y v\n\
mp y a v v p w=10u l=1u as=10p ad=10p ps=10u pd=10u\n\
mn y a 0 0 n w=5u l=1u as=10p ad=10p ps=10u pd=10u\n\
.ends\n\
x1 1 2 9 inv\n\
x2 2 3 9 inv\n\
x3 3 1 9 inv\n\
c1 1 0 10f\n\
.model n nmos(level=2 vto=0.7 kp=100u tox=20n cgso=0.2n cgdo=0.2n cj=0.3m cjsw=0.3n gamma=0.4)\n\
.model p pmos(level=2 vto=-0.7 kp=40u tox=20n cgso=0.2n cgdo=0.2n cj=0.3m cjsw=0.3n gamma=0.4)\n\
.ic v(1)=0\n\
.tran 0.05n 20n\n\
.end\n",
&["v(1)", "v(2)", "v(3)"],417,&[(69,2.955658112789525e-09,&[2.2278191252711497, 0.033586471578530314, 2.653489904612306]),(139,6.340946455909402e-09,&[1.140235830574609, 0.0274999080059549, 2.842191293363086]),(208,9.72316257818496e-09,&[0.48492539361420267, 0.4429550097989366, 2.947041374143111]),(277,1.312242362042151e-08,&[0.19543384875257175, 1.306225906950068, 3.069171447673179]),(347,1.659555259103442e-08,&[0.004579231671615437, 2.7285436367834204, 1.5635596342291525]),(416,2e-08,&[0.5121183998028332, 2.936396706177805, 0.3231310060281747])]),
("ring of level 3\n\
vdd 9 0 3\n\
.subckt inv a y v\n\
mp y a v v p w=10u l=1u as=10p ad=10p ps=10u pd=10u\n\
mn y a 0 0 n w=5u l=1u as=10p ad=10p ps=10u pd=10u\n\
.ends\n\
x1 1 2 9 inv\n\
x2 2 3 9 inv\n\
x3 3 1 9 inv\n\
c1 1 0 10f\n\
.model n nmos(level=3 vto=0.7 kp=100u tox=20n cgso=0.2n cgdo=0.2n cj=0.3m cjsw=0.3n gamma=0.4 )\n\
.model p pmos(level=3 vto=-0.7 kp=40u tox=20n cgso=0.2n cgdo=0.2n cj=0.3m cjsw=0.3n gamma=0.4 )\n\
.ic v(1)=0\n\
.tran 0.05n 20n\n\
.end\n",
&["v(1)", "v(2)", "v(3)"],430,&[(72,3.081844027572362e-09,&[0.12088254406035706, 2.109518821224574, 2.93658561779012]),(143,6.423494625186764e-09,&[0.17519142678098126, 2.839567853524883, 0.6807575240152104]),(214,9.792269359142548e-09,&[2.083198179946173, 2.905458480915243, 0.08186729893127753]),(286,1.3198475509446159e-08,&[2.9644649041377336, 0.2366992732528552, 0.9560224758257079]),(358,1.664138734079803e-08,&[0.4368473691515769, 0.5559198850913342, 2.960584407358369]),(429,2e-08,&[0.02591767915830203, 2.6279770748072395, 2.0110938767956554])]),
("ring of level 6\n\
vdd 9 0 3\n\
.subckt inv a y v\n\
mp y a v v p w=10u l=1u as=10p ad=10p ps=10u pd=10u\n\
mn y a 0 0 n w=5u l=1u as=10p ad=10p ps=10u pd=10u\n\
.ends\n\
x1 1 2 9 inv\n\
x2 2 3 9 inv\n\
x3 3 1 9 inv\n\
c1 1 0 10f\n\
.model n nmos(level=6 vto=0.7 kc=5e-5 nc=1.2 kv=1 nv=0.6 tox=20n cgso=0.2n cgdo=0.2n cj=0.3m cjsw=0.3n gamma=0.4 lambda=0.02)\n\
.model p pmos(level=6 vto=-0.7 kc=2e-5 nc=1.2 kv=1 nv=0.6 tox=20n cgso=0.2n cgdo=0.2n cj=0.3m cjsw=0.3n gamma=0.4 lambda=0.02)\n\
.ic v(1)=0\n\
.tran 0.05n 20n\n\
.end\n",
&["v(1)", "v(2)", "v(3)"],408,&[(68,3.0600381897363574e-09,&[0.16878385362804582, 2.8011435518430643, 0.9216389142278628]),(136,6.460038189736337e-09,&[2.67177404365013, 1.2518913822841444, 0.08954803422548052]),(204,9.860038189736352e-09,&[1.5626608840250535, 0.05833543340779947, 2.7527004511966506]),(271,1.3210038189736382e-08,&[0.06305011164778343, 2.4044888829245723, 2.3285725297020066]),(339,1.6610038189736413e-08,&[2.1600395208208125, 2.5719414077467078, 0.04575739774460222]),(407,2e-08,&[2.7664723138122724, 0.09616619012121136, 2.085737298027159])]),
("b322\n\
vdd d 0 3.3\n\
vin i 0 pulse(0 3.3 1n 0.1n 0.1n 4n 10n)\n\
m1 o i 0 0 n w=2u l=0.35u m=3 off\n\
m2 o i d d p w=4u l=0.35u\n\
m3 q o 0 0 n w=2u l=0.35u\n\
m4 q o d d p w=4u l=0.35u\n\
c1 q 0 20f\n\
r1 o 0 1meg\n\
.model n nmos level=8 version=3.2.2\n\
.model p pmos level=8 version=3.2.2\n\
.tran 0.1n 20n\n\
.end\n",
&["v(o)", "v(q)"],238,&[(47,3.1221929330098017e-09,&[-8.210374992698166e-06, 3.2999985546889286]),(95,7.302768728434362e-09,&[3.2924532264271487, 6.014462907303699e-09]),(142,1.1221396111427324e-08,&[0.015933675451062886, 0.3714352424953552]),(190,1.5305e-08,&[1.7233799875219, 3.5040552782081136]),(237,2e-08,&[3.2924532265467152, 6.050414140757541e-09])]),
("pass b324\n\
vc c 0 pulse(0 3.3 1n 0.2n 0.2n 6n 12n)\n\
vb cb 0 pulse(3.3 0 1n 0.2n 0.2n 6n 12n)\n\
va a 0 sin(1.6 1.6 100meg)\n\
vdd d 0 3.3\n\
m1 a c b 0 n w=2u l=0.35u ad=1p as=1p pd=4u ps=4u\n\
m2 a cb b d p w=4u l=0.35u ad=2p as=2p pd=6u ps=6u\n\
c1 b 0 50f\n\
r1 b 0 100k\n\
.model n nmos level=49 version=3.2.4 rsh=10\n\
.model p pmos level=49 version=3.2.4 rsh=10\n\
.tran 0.1n 30n\n\
.end\n",
&["v(b)"],338,&[(67,5.4500000000000025e-09,&[2.0165283098564135]),(135,1.164999999999997e-08,&[0.046413697057881426]),(202,1.7750000000000017e-08,&[0.00984161670194135]),(270,2.3950000000000042e-08,&[0.24518411292776518]),(337,3.0000000000000004e-08,&[0.6741764921109562])]),
("b48\n\
vdd d 0 1.2\n\
vin i 0 pulse(0 1.2 1n 0.1n 0.1n 4n 10n)\n\
m1 o i 0 0 n w=1u l=0.1u \n\
m2 o i d d p w=2u l=0.1u\n\
m3 q o 0 0 n w=1u l=0.1u\n\
m4 q o d d p w=2u l=0.1u\n\
c1 q 0 20f\n\
r1 o 0 1meg\n\
.model n nmos level=14 version=4.8.3\n\
.model p pmos level=14 version=4.8.3\n\
.tran 0.1n 20n\n\
.end\n",
&["v(o)", "v(q)"],248,&[(49,3.206746626501774e-09,&[6.275668862486261e-06, 1.2000019001327875]),(99,7.230693606140938e-09,&[1.1995151617617512, -2.0567674730099957e-07]),(148,1.1204245489533857e-08,&[-0.0011899946886567148, 1.2005188190396205]),(198,1.5296813161097426e-08,&[1.2001924444120378, -0.0007345625789822177]),(247,2e-08,&[1.1995159896013532, 7.820154476739044e-08])]),
("pass b48r\n\
vc c 0 pulse(0 1.2 1n 0.2n 0.2n 6n 12n)\n\
vb cb 0 pulse(1.2 0 1n 0.2n 0.2n 6n 12n)\n\
va a 0 sin(0.6 0.6 100meg)\n\
vdd d 0 1.2\n\
m1 a c b 0 n w=1u l=0.1u ad=1p as=1p pd=4u ps=4u\n\
m2 a cb b d p w=2u l=0.1u ad=2p as=2p pd=6u ps=6u\n\
c1 b 0 50f\n\
r1 b 0 100k\n\
.model n nmos level=54 version=4.8.3 rshg=0.4 rsh=5 alpha0=1e-7 beta0=20 agidl=1e-10\n\
.model p pmos level=54 version=4.8.3 rshg=0.4 rsh=5 alpha0=1e-7 beta0=20 agidl=1e-10\n\
.tran 0.1n 30n\n\
.end\n",
&["v(b)"],343,&[(68,5.409216128236833e-09,&[0.4590428447912912]),(137,1.174999999999997e-08,&[0.00850427651351884]),(205,1.779473479321746e-08,&[0.0087635615018093]),(274,2.4050000000000043e-08,&[0.14787446190530837]),(342,3.0000000000000004e-08,&[0.5809337612203889])]),
("VDMOS half bridge\n\
v1 a 0 24\n\
v2 g 0 pulse(0 10 0 10n 10n 0.3u 0.7u)\n\
v3 h s pulse(10 0 0 10n 10n 0.35u 0.7u)\n\
r2 g gl 3\n\
r3 h gh 3\n\
m1 a gh s nv\n\
m2 s gl 0 nv\n\
l1 s o 10u\n\
c1 o 0 1u\n\
ro o 0 2\n\
.tran 5n 0.6u\n\
.model nv vdmos(vto=3 kp=20 lambda=.01 theta=.05 rd=.05 rq=.1 vq=5 rs=.02 rg=1 rb=.01 cgs=1n cgdmax=1n cgdmin=50p a=.5 cjo=500p vj=.7 tt=20n vp=.5 is=1e-12)\n\
.end\n",
&["v(s)", "v(gl)", "v(gh)", "v(o)"],184,&[(46,1.2439934384609788e-07,&[-0.7480068172064337, 9.9996423337986, -0.7482834635445268, 22.861594540987873]), (92,3.1548036552750884e-07,&[-0.7465662275579198, 7.481044392146561, -0.7463076239446824, 22.77297324308174]), (183,6e-07,&[22.97325022152881, -2.4556387208996e-05, 32.97269709991112, 22.566349388367765])]),
("complementary VDMOS inverter\n\
v1 a 0 12\n\
v2 g 0 pulse(0 12 0 50n 50n 0.4u 1u)\n\
r1 g gg 10\n\
m1 o gg 0 nv\n\
m2 o gg a pv\n\
c1 o 0 1n\n\
rl o 0 1k\n\
.tran 5n 1u\n\
.model nv vdmos(vto=3 kp=20 lambda=.01 theta=.05 rd=.05 rq=.1 vq=5 rs=.02 rg=1 rb=.01 cgs=1n cgdmax=1n cgdmin=50p a=.5 cjo=500p vj=.7 tt=20n vp=.5 is=1e-12)\n\
.model pv vdmos(pchan vto=-3 kp=10 rd=.05 rs=.02 rg=1 rb=.01 cgs=1n cgdmax=1n cgdmin=50p cjo=500p tt=20n is=1e-12)\n\
.end\n",
&["v(gg)", "v(o)"],229,&[(57,2.1584635950083747e-07,&[11.92488189676035, 0.00018333927849525594]), (114,4.780388843111399e-07,&[9.54817807841061, -0.007805048004160594]), (171,7.198480530500095e-07,&[0.016810286946595365, 11.99906127327961]), (228,1e-06,&[2.084549961978155e-06, 11.998993765216097])]),
("VDMOS latch that starts off on one side\n\
v1 a 0 12\n\
r1 a x 1k\n\
r2 a z 1.1k\n\
m1 x z 0 n0 off\n\
m2 z x 0 n0 m=2\n\
v3 k 0 pulse(0 5 10n 1n 1n 100n 1u)\n\
c1 k x 1n\n\
.tran 2n 400n\n\
.model n0 vdmos(vto=2 kp=5 cgs=.5n bv=60)\n\
.end\n",
&["v(x)", "v(z)"],230,&[(57,7.813699097768963e-08,&[1.9973587379312634, 0.7776319719726739]), (115,1.7318233984056906e-07,&[0.8639822697855996, -0.037524727294121596]), (172,2.8718233984056857e-07,&[1.506342197181846, 0.6655656384833464]), (229,4.0000000000000003e-07,&[1.9893908832243405, 1.1368842170384443])]),
("body diode of a VDMOS that turns off softly\n\
v1 a 0 sin(0 5 1meg)\n\
r1 a d 2\n\
m1 d g 0 nv\n\
v2 g 0 1\n\
.tran 5n 2u\n\
.model nv vdmos(vto=3 kp=20 lambda=.01 theta=.05 rd=.05 rq=.1 vq=5 rs=.02 rg=1 rb=.01 cgs=1n cgdmax=1n cgdmin=50p a=.5 cjo=500p vj=.7 tt=20n vp=.5 is=1e-12)\n\
.end\n",
&["v(d)"],412,&[(103,4.6128433886834924e-07,&[1.256790130385812]), (206,9.762843388683445e-07,&[-0.671101811252886]), (309,1.4912843388683396e-06,&[0.34418941090681987]), (411,2e-06,&[-0.23397032128184878])]),
("heated step\n\
m1 d g 0 tj tc mm thermal\n\
.model mm vdmos(nchan vto=3 kp=10 rd=20m rs=5m rg=2 rb=5m rthjc=1 rthca=20 cthj=5m mu=-1.3 texp0=1.5 tcvth=-5m cgs=1n cgdmin=20p cgdmax=1n cjo=500p tt=50n)\n\
vd vdd 0 20\n\
r1 vdd d 5\n\
vg g 0 pulse(0 10 1m 1u 1u 5m 10m)\n\
.tran 50u 20m\n\
.end\n",
&["v(d)", "v(tj)", "v(tc)"],505,&[(126,0.005054031254602647,&[0.15646172589348534, 27.493855378832112, 27.470338456030582]), (252,0.009680446380585492,&[20.000000069304253, 27.58587366303514, 27.55797491717632]), (378,0.015435381133015985,&[0.15697133022454351, 28.095282550643688, 28.043126238708272]), (504,0.02,&[19.999999932010233, 28.116486160707648, 28.0633201530549])]),
("heated pmos quasi\n\
m1 0 g s a1 a2 mm thermal\n\
.model mm vdmos(pchan vto=-3 kp=5 rd=50m rs=5m rq=0.1 vq=5 rthjc=2 rthca=10 cthj=10u mu=-1.3 tcvth=5m cgs=1n cgdmin=20p cgdmax=1n cjo=500p is=1p trd1=4m)\n\
vd vdd 0 20\n\
r1 vdd s 3\n\
vg g 0 pulse(20 5 10u 1u 1u 50u 100u)\n\
.tran 0.5u 60u\n\
.end\n",
&["v(s)", "v(a1)"],141,&[(35,1.0535122807672138e-05,&[15.73238630822036, 27.397027805416958]), (70,2.522985952251759e-05,&[9.110209167750876, 72.97380425604649]), (105,4.272985952251754e-05,&[8.995573886714794, 120.52464723537197]), (140,5.9999999999999995e-05,&[8.895236662490856, 161.00578734431022])]),
("heated recovery\n\
m1 d 0 0 a1 a2 mm thermal\n\
.model mm vdmos(nchan vto=3 kp=10 rd=20m rs=5m rb=5m rthjc=1 rthca=20 cthj=1u cjo=500p tt=50n vp=0.3 is=1p)\n\
v1 a 0 pulse(-10 20 100n 10n 10n 200n 400n)\n\
r1 a d 2\n\
.tran 1n 500n\n\
.end\n",
&["v(d)", "v(a1)"],521,&[(130,1.1729702901451478e-07,&[10.203204080910893, 93.5133225574691]), (260,2.4729702901451446e-07,&[19.998369704277753, 93.12035328231076]), (390,3.7012500000000097e-07,&[-0.6720077322480964, 92.80079126922583]), (520,5.000000000000001e-07,&[-0.6805419736026512, 92.76909335807957])]),
("heated uic\n\
m1 d g 0 tj tc mm thermal icvgs=1\n\
.model mm vdmos(nchan vto=3 kp=10 rd=20m rs=5m rg=2 rb=5m rthjc=1 rthca=20 cthj=5u cgs=1n cgdmin=20p cgdmax=1n cjo=500p tt=50n)\n\
vd vdd 0 20\n\
l1 vdd d 1u\n\
r1 vdd d 50\n\
vg g 0 pulse(0 10 0 100n 100n 2u 4u)\n\
.tran 20n 6u uic\n\
.end\n",
&["v(d)", "v(tj)"],394,&[(98,1.2048556379409268e-06,&[0.8840635025683361, 1.9604845949128489]), (197,2.6180109441039454e-06,&[19.999989173687045, 48.82170993142173]), (295,4.1e-06,&[0.07043417174029001, 48.52544380124062]), (393,6e-06,&[1.624087654571921, 56.285383742589254])]),
("vbic inverter\n\
vcc a 0 5\n\
vin i 0 pulse(0 3 2n 1n 1n 20n 50n)\n\
rb i b 1k\n\
rc a c 1k\n\
q1 c b 0 0 vn\n\
.model vn npn level=4 is=2e-16 nf=1.01 nr=1.02 ibei=1e-18 iben=4e-15 nen=2 ibci=1e-16 ibcn=1e-14 ncn=2 vef=80 ver=15 ikf=3m ikr=2m cje=2p cjc=.5p pe=.78 pc=.69 me=.32 mc=.39 fc=.85 tf=50p tr=3n xtf=1.2 vtf=4 itf=1m qtf=.01 cbco=40f cbeo=.1p rcx=2 rci=5 rbx=10 rbi=30 re=.8 rs=4 rbp=12 wbe=.8 gamm=2e-13 vo=1 hrcf=1.5 cjep=.3p cjcp=1p ccso=.2p isp=1e-17 wsp=.6 ikp=5m ibeip=1e-17 ibcip=1e-16 avc1=.02 avc2=2 aje=.02 ajc=.01 vrt=3 art=.1\n\
.tran 0.2n 60n\n\
.end\n",
&["v(c)", "v(b)"],328,&[(82,1.3700000000000007e-08,&[0.09786818933842431, 0.8903548429881551]), (164,2.8899999999999964e-08,&[1.0321068636301525, 0.7910791852318587]), (246,4.5300000000000095e-08,&[4.997164405448392, 0.009744098388479998]), (327,6.000000000000001e-08,&[0.10334580509396182, 0.890191697083264])]),
("vbic pair\n\
vcc a 0 5\n\
vee e 0 -5\n\
vin i 0 sin(0 0.2 50meg)\n\
rc1 a c1 1k\n\
rc2 a c2 1k\n\
re x e 4k\n\
q1 c1 i x e vn\n\
q2 c2 0 x e vn\n\
qp c1 c2 a 0 vp\n\
rl c1 0 10k\n\
.model vn npn level=4 is=2e-16 nf=1.01 nr=1.02 ibei=1e-18 iben=4e-15 nen=2 ibci=1e-16 ibcn=1e-14 ncn=2 vef=80 ver=15 ikf=3m ikr=2m cje=2p cjc=.5p pe=.78 pc=.69 me=.32 mc=.39 fc=.85 tf=50p tr=3n xtf=1.2 vtf=4 itf=1m qtf=.01 cbco=40f cbeo=.1p rcx=2 rci=5 rbx=10 rbi=30 re=.8 rs=4 rbp=12 wbe=.8 gamm=2e-13 vo=1 hrcf=1.5 cjep=.3p cjcp=1p ccso=.2p isp=1e-17 wsp=.6 ikp=5m ibeip=1e-17 ibcip=1e-16 avc1=.02 avc2=2 aje=.02 ajc=.01 vrt=3 art=.1\n\
.model vp pnp level=4 is=2e-16 nf=1.01 nr=1.02 ibei=1e-18 iben=4e-15 nen=2 ibci=1e-16 ibcn=1e-14 ncn=2 vef=80 ver=15 ikf=3m ikr=2m cje=2p cjc=.5p pe=.78 pc=.69 me=.32 mc=.39 fc=.85 tf=50p tr=3n xtf=1.2 vtf=4 itf=1m qtf=.01 cbco=40f cbeo=.1p rcx=2 rci=5 rbx=10 rbi=30 re=.8 rs=4 rbp=12 wbe=.8 gamm=2e-13 vo=1 hrcf=1.5 cjep=.3p cjcp=1p ccso=.2p isp=1e-17 wsp=.6 ikp=5m ibeip=1e-17 ibcip=1e-16 avc1=.02 avc2=2 aje=.02 ajc=.01 vrt=3 art=.1\n\
.tran 0.5n 60n\n\
.end\n",
&["v(c1)", "v(c2)", "v(x)"],128,&[(32,1.2639999999999998e-08,&[1.7338584544328213, 4.007885671675512, -0.7778048578180268]), (64,2.8640000000000027e-08,&[1.5694626157755804, 4.040872317048117, -0.6838804089362585]), (96,4.463999999999997e-08,&[1.565143084054307, 4.041345497065001, -0.5786214306373225]), (127,6.000000000000001e-08,&[1.6918823704350179, 4.020113378801199, -0.751244623240396])]),
("vbic latch off\n\
vcc a 0 5\n\
r1 a x 1k\n\
r2 a z 1k\n\
rb1 x bz 10k\n\
rb2 z bx 10k\n\
q1 x bx 0 0 vn off\n\
q2 z bz 0 0 vn\n\
c1 k bx 1p\n\
vk k 0 pulse(0 3 5n 0.5n 0.5n 20n 50n)\n\
.model vn npn level=9 is=1e-16 ibei=1e-18 cje=1p cjc=0.5p tf=20p tr=1n\n\
.tran 0.2n 40n\n\
.end\n",
&["v(x)", "v(z)"],224,&[(55,8.112159427678002e-09,&[0.08488762756453118, 1.8880860836519986]), (111,1.9312159427677972e-08,&[0.07939475224307672, 4.185594225682557]), (167,2.8953181726132685e-08,&[3.0515397470227774, 3.0613843317703253])]),
("vbic uic\n\
vcc a 0 5\n\
rc a c 1k\n\
rb a b 20k\n\
q1 c b 0 0 vn icvbe=0.4 icvce=3\n\
cl c 0 1p\n\
.model vn npn level=4 is=2e-16 nf=1.01 nr=1.02 ibei=1e-18 iben=4e-15 nen=2 ibci=1e-16 ibcn=1e-14 ncn=2 vef=80 ver=15 ikf=3m ikr=2m cje=2p cjc=.5p pe=.78 pc=.69 me=.32 mc=.39 fc=.85 tf=50p tr=3n xtf=1.2 vtf=4 itf=1m qtf=.01 cbco=40f cbeo=.1p rcx=2 rci=5 rbx=10 rbi=30 re=.8 rs=4 rbp=12 wbe=.8 gamm=2e-13 vo=1 hrcf=1.5 cjep=.3p cjcp=1p ccso=.2p isp=1e-17 wsp=.6 ikp=5m ibeip=1e-17 ibcip=1e-16 avc1=.02 avc2=2 aje=.02 ajc=.01 vrt=3 art=.1\n\
.tran 0.2n 30n uic\n\
.end\n",
&["v(c)", "v(b)"],171,&[(42,4.447008375182933e-09,&[3.2087208797859756, 0.8101760047748122]), (85,1.3047008375182939e-08,&[1.0837232854358938, 0.8334768022765389]), (128,2.164700837518289e-08,&[0.23155507050305146, 0.8399584182112655]), (170,3.0000000000000004e-08,&[0.15878794672768645, 0.840471474921356])]),
("vbic heat\n\
vcc a 0 5\n\
vin i 0 pulse(0.6 0.9 5n 1n 1n 100n 200n)\n\
rb i b 10\n\
rc a c 20\n\
q1 c b 0 0 t vn\n\
.model vn npn level=4 is=2e-16 nf=1.01 nr=1.02 ibei=1e-18 iben=4e-15 nen=2 ibci=1e-16 ibcn=1e-14 ncn=2 vef=80 ver=15 ikf=3m ikr=2m cje=2p cjc=.5p pe=.78 pc=.69 me=.32 mc=.39 fc=.85 tf=50p tr=3n xtf=1.2 vtf=4 itf=1m qtf=.01 cbco=40f cbeo=.1p rcx=2 rci=5 rbx=10 rbi=30 re=.8 rs=4 rbp=12 wbe=.8 gamm=2e-13 vo=1 hrcf=1.5 cjep=.3p cjcp=1p ccso=.2p isp=1e-17 wsp=.6 ikp=5m ibeip=1e-17 ibcip=1e-16 avc1=.02 avc2=2 aje=.02 ajc=.01 vrt=3 art=.1 rth=300 cth=1e-10 selft=1 xre=1.5 xrbi=.8 tnf=.0001\n\
.tran 1n 250n\n\
.end\n",
&["v(c)", "v(t)"],277,&[(138,1.1814711333943237e-07,&[4.999862522842047, 18.476132678981777]), (207,1.8714711333943208e-07,&[4.999957536569684, 1.855813078213617])]),
("vbic delay\n\
vcc a 0 5\n\
vin i 0 pulse(0 3 2n 1n 1n 20n 50n)\n\
rb i b 1k\n\
rc a c 1k\n\
q1 c b 0 0 vn\n\
.model vn npn level=4 is=2e-16 nf=1.01 nr=1.02 ibei=1e-18 iben=4e-15 nen=2 ibci=1e-16 ibcn=1e-14 ncn=2 vef=80 ver=15 ikf=3m ikr=2m cje=2p cjc=.5p pe=.78 pc=.69 me=.32 mc=.39 fc=.85 tf=50p tr=3n xtf=1.2 vtf=4 itf=1m qtf=.01 cbco=40f cbeo=.1p rcx=2 rci=5 rbx=10 rbi=30 re=.8 rs=4 rbp=12 wbe=.8 gamm=2e-13 vo=1 hrcf=1.5 cjep=.3p cjcp=1p ccso=.2p isp=1e-17 wsp=.6 ikp=5m ibeip=1e-17 ibcip=1e-16 avc1=.02 avc2=2 aje=.02 ajc=.01 vrt=3 art=.1 td=20p\n\
.tran 0.2n 60n\n\
.end\n",
&["v(c)", "v(b)"],328,&[(82,1.3698741868541795e-08,&[0.0978646249141433, 0.8903565678347997]), (164,2.8899999999999964e-08,&[1.0285019063279255, 0.7908718814352838]), (246,4.5300000000000095e-08,&[4.997160948197769, 0.009756311654735767]), (327,6.000000000000001e-08,&[0.10333816917234119, 0.8901962759441666])]),
("vbic ring\n\
vcc a 0 3\n\
r1 a c1 1k\n\
r2 a c2 1k\n\
r3 a c3 1k\n\
q1 c1 b1 0 0 vn\n\
q2 c2 b2 0 0 vn\n\
q3 c3 b3 0 0 vn\n\
rb1 c3 b1 300\n\
rb2 c1 b2 300\n\
rb3 c2 b3 300\n\
vk k 0 pulse(0 1 0.1n 0.1n)\n\
ck k b1 0.1p\n\
.model vn npn level=4 is=1e-16 ibei=1e-18 cje=0.2p cjc=0.1p tf=20p tr=0.2n rcx=5 rbx=20 re=1\n\
.tran 10p 4n\n\
.end\n",
&["v(c1)", "v(c2)", "v(c3)"],414,&[(103,9.028689998406417e-10,&[1.0700828532376998, 0.06211524717354549, 1.2862383232476138]), (207,1.94286899984064e-09,&[1.323341305840106, 0.479330659955857, 0.05556541061298825]), (310,2.9728689998406577e-09,&[0.052809683245183425, 1.3374778943971315, 0.24887275928042565]), (413,4e-09,&[0.14593939781060594, 0.056733931884297144, 1.346731842662863])]),
("vbic heat uic\n\
vcc a 0 5\n\
vin i 0 pulse(0.6 0.9 5n 1n 1n 100n 200n)\n\
rb i b 10\n\
rc a c 20\n\
q1 c b 0 0 t vn\n\
.model vn npn level=4 is=2e-16 nf=1.01 nr=1.02 ibei=1e-18 iben=4e-15 nen=2 ibci=1e-16 ibcn=1e-14 ncn=2 vef=80 ver=15 ikf=3m ikr=2m cje=2p cjc=.5p pe=.78 pc=.69 me=.32 mc=.39 fc=.85 tf=50p tr=3n xtf=1.2 vtf=4 itf=1m qtf=.01 cbco=40f cbeo=.1p rcx=2 rci=5 rbx=10 rbi=30 re=.8 rs=4 rbp=12 wbe=.8 gamm=2e-13 vo=1 hrcf=1.5 cjep=.3p cjcp=1p ccso=.2p isp=1e-17 wsp=.6 ikp=5m ibeip=1e-17 ibcip=1e-16 avc1=.02 avc2=2 aje=.02 ajc=.01 vrt=3 art=.1 rth=300 cth=1e-10 selft=1 xre=1.5 xrbi=.8 tnf=.0001\n\
.tran 1n 250n uic\n\
.end\n",
&["v(c)", "v(t)"],288,&[(144,1.1314708901485024e-07,&[4.999887059445859, 21.827639736126144]), (216,1.8514708901484993e-07,&[4.999957155510158, 1.98375535138693])]),
("vbic 5-term selft=0\n\
vcc a 0 5\n\
vin i 0 pulse(0 3 2n 1n 1n 20n 50n)\n\
rb i b 1k\n\
rc a c 1k\n\
rt t 0 1k\n\
q1 c b 0 0 t vn\n\
.model vn npn level=4 is=2e-16 nf=1.01 nr=1.02 ibei=1e-18 iben=4e-15 nen=2 ibci=1e-16 ibcn=1e-14 ncn=2 vef=80 ver=15 ikf=3m ikr=2m cje=2p cjc=.5p pe=.78 pc=.69 me=.32 mc=.39 fc=.85 tf=50p tr=3n xtf=1.2 vtf=4 itf=1m qtf=.01 cbco=40f cbeo=.1p rcx=2 rci=5 rbx=10 rbi=30 re=.8 rs=4 rbp=12 wbe=.8 gamm=2e-13 vo=1 hrcf=1.5 cjep=.3p cjcp=1p ccso=.2p isp=1e-17 wsp=.6 ikp=5m ibeip=1e-17 ibcip=1e-16 avc1=.02 avc2=2 aje=.02 ajc=.01 vrt=3 art=.1 td=20p rth=300 cth=1e-10 selft=0\n\
.tran 0.2n 60n\n\
.end\n",
&["v(c)", "v(b)"],328,&[(82,1.3698741868541795e-08,&[0.0978646249141433, 0.8903565678347997]), (164,2.8899999999999964e-08,&[1.0285019063279255, 0.7908718814352838]), (246,4.5300000000000095e-08,&[4.997160948197769, 0.009756311654735767]), (327,6.000000000000001e-08,&[0.10333816917234119, 0.8901962759441666])]),
("vbic 5-term selft=0 uic\n\
vcc a 0 5\n\
rc a c 1k\n\
rb a b 20k\n\
rt t 0 1k\n\
q1 c b 0 0 t vn ic=0.4 icvce=3\n\
cl c 0 1p\n\
.model vn npn level=4 is=2e-16 nf=1.01 nr=1.02 ibei=1e-18 iben=4e-15 nen=2 ibci=1e-16 ibcn=1e-14 ncn=2 vef=80 ver=15 ikf=3m ikr=2m cje=2p cjc=.5p pe=.78 pc=.69 me=.32 mc=.39 fc=.85 tf=50p tr=3n xtf=1.2 vtf=4 itf=1m qtf=.01 cbco=40f cbeo=.1p rcx=2 rci=5 rbx=10 rbi=30 re=.8 rs=4 rbp=12 wbe=.8 gamm=2e-13 vo=1 hrcf=1.5 cjep=.3p cjcp=1p ccso=.2p isp=1e-17 wsp=.6 ikp=5m ibeip=1e-17 ibcip=1e-16 avc1=.02 avc2=2 aje=.02 ajc=.01 vrt=3 art=.1 td=20p rth=300 cth=1e-10 selft=0\n\
.tran 0.2n 30n uic\n\
.end\n",
&["v(c)", "v(b)"],171,&[(42,4.4470083751879626e-09,&[3.2117881620736384, 0.8103352333378016]), (85,1.3047008375187968e-08,&[1.084130239039865, 0.8334956457522775]), (128,2.1647008375187918e-08,&[0.23167304574599315, 0.8399597101152635]), (170,3.0000000000000004e-08,&[0.15879112018614475, 0.8404716844269411])]),
("vbic heat 75C\n\
.temp 75\n\
vcc a 0 5\n\
vin i 0 pulse(0.5 0.8 5n 1n 1n 100n 200n)\n\
rb i b 10\n\
rc a c 20\n\
q1 c b 0 0 t vn\n\
.model vn npn level=4 is=2e-16 nf=1.01 nr=1.02 ibei=1e-18 iben=4e-15 nen=2 ibci=1e-16 ibcn=1e-14 ncn=2 vef=80 ver=15 ikf=3m ikr=2m cje=2p cjc=.5p pe=.78 pc=.69 me=.32 mc=.39 fc=.85 tf=50p tr=3n xtf=1.2 vtf=4 itf=1m qtf=.01 cbco=40f cbeo=.1p rcx=2 rci=5 rbx=10 rbi=30 re=.8 rs=4 rbp=12 wbe=.8 gamm=2e-13 vo=1 hrcf=1.5 cjep=.3p cjcp=1p ccso=.2p isp=1e-17 wsp=.6 ikp=5m ibeip=1e-17 ibcip=1e-16 avc1=.02 avc2=2 aje=.02 ajc=.01 vrt=3 art=.1 rth=300 cth=1e-10 selft=1 xre=1.5 xrbi=.8 tnf=.0001\n\
.tran 1n 250n\n\
.end\n",
&["v(c)", "v(t)"],279,&[(69,5.591713871776557e-08,&[4.818992635665028, 10.171438036832464]), (139,1.1841992812881753e-07,&[4.999973462635115, 8.613648396616341]), (209,1.8841992812881724e-07,&[4.999968032018287, 0.8376299230067066]), (278,2.5000000000000004e-07,&[4.820308989610385, 9.688995310963023])]),
("vbic heat delay uic\n\
vcc a 0 5\n\
vin i 0 pulse(0.6 0.9 5n 1n 1n 100n 200n)\n\
rb i b 10\n\
rc a c 20\n\
q1 c b 0 0 t vn ic=0.5 icvce=2\n\
.model vn npn level=4 is=2e-16 nf=1.01 nr=1.02 ibei=1e-18 iben=4e-15 nen=2 ibci=1e-16 ibcn=1e-14 ncn=2 vef=80 ver=15 ikf=3m ikr=2m cje=2p cjc=.5p pe=.78 pc=.69 me=.32 mc=.39 fc=.85 tf=50p tr=3n xtf=1.2 vtf=4 itf=1m qtf=.01 cbco=40f cbeo=.1p rcx=2 rci=5 rbx=10 rbi=30 re=.8 rs=4 rbp=12 wbe=.8 gamm=2e-13 vo=1 hrcf=1.5 cjep=.3p cjcp=1p ccso=.2p isp=1e-17 wsp=.6 ikp=5m ibeip=1e-17 ibcip=1e-16 avc1=.02 avc2=2 aje=.02 ajc=.01 vrt=3 art=.1 td=20p rth=300 cth=1e-10 selft=1 xre=1.5 xrbi=.8 tnf=.0001\n\
.tran 1n 250n uic\n\
.end\n",
&["v(c)", "v(t)"],288,&[(72,4.805000000000003e-08,&[4.605958138830991, 19.733727372940205]), (144,1.1315239859608223e-07,&[4.99986786437316, 21.822590036264867]), (216,1.8515239859608192e-07,&[4.999944364749091, 1.983296956466095]), (287,2.5000000000000004e-07,&[4.603640105728524, 20.512198550190302])]),
("vbic latch off with large area\n\
vcc a 0 5\n\
r1 a x 1k\n\
r2 a z 1k\n\
rb1 x bz 10k\n\
rb2 z bx 10k\n\
q1 x bx 0 0 vn area=1e4 off\n\
q2 z bz 0 0 vn area=1e4\n\
c1 k bx 1p\n\
vk k 0 pulse(0 3 5n 0.5n 0.5n 20n 50n)\n\
.model vn npn level=9 is=1e-16 ibei=1e-18 cje=1p cjc=0.5p tf=20p tr=1n\n\
.tran 0.2n 40n\n\
.end\n",
&["v(x)", "v(z)"],222,&[(55,8.400000000000002e-09,&[0.971042625308297, 0.970882830222076]), (111,1.959999999999997e-08,&[0.9708305068551124, 0.9707589398015783]), (166,2.9048253375144008e-08,&[0.9705106801735776, 0.9706647513113325]), (221,4e-08,&[0.9704282520507677, 0.9705661941468172])]),
("vbic inverter with m and gmin\n\
.options gmin=1e-10\n\
vcc a 0 5\n\
vin i 0 pulse(0 3 2n 1n 1n 20n 50n)\n\
rb i b 1k\n\
rc a c 1k\n\
q1 c b 0 0 vn m=3 area=2\n\
.model vn npn level=4 is=2e-16 nf=1.01 nr=1.02 ibei=1e-18 iben=4e-15 nen=2 ibci=1e-16 ibcn=1e-14 ncn=2 vef=80 ver=15 ikf=3m ikr=2m cje=2p cjc=.5p pe=.78 pc=.69 me=.32 mc=.39 fc=.85 tf=50p tr=3n xtf=1.2 vtf=4 itf=1m qtf=.01 cbco=40f cbeo=.1p rcx=2 rci=5 rbx=10 rbi=30 re=.8 rs=4 rbp=12 wbe=.8 gamm=2e-13 vo=1 hrcf=1.5 cjep=.3p cjcp=1p ccso=.2p isp=1e-17 wsp=.6 ikp=5m ibeip=1e-17 ibcip=1e-16 avc1=.02 avc2=2 aje=.02 ajc=.01 vrt=3 art=.1\n\
.tran 0.2n 60n\n\
.end\n",
&["v(c)", "v(b)"],327,&[(1,2.0000000000000004e-12,&[4.999998499936433, 1.00006347902859e-06]), (81,1.3500000000000007e-08,&[1.4627236928987675, 0.7928039435358838]), (163,2.8699999999999966e-08,&[0.13711740468184386, 0.7558184042400057]), (245,4.510000000000009e-08,&[2.522291197090494, 0.7154793701432868]), (326,6.000000000000001e-08,&[0.37572888108951186, 0.7942405434273234])]),
("vbic latch off with model dtemp\n\
vcc a 0 5\n\
r1 a x 1k\n\
r2 a z 1k\n\
rb1 x bz 10k\n\
rb2 z bx 10k\n\
q1 x bx 0 0 vn off\n\
q2 z bz 0 0 vn\n\
c1 k bx 1p\n\
vk k 0 pulse(0 3 5n 0.5n 0.5n 20n 50n)\n\
.model vn npn level=9 is=1e-16 ibei=1e-18 cje=1p cjc=0.5p tf=20p tr=1n dtemp=150\n\
.tran 0.2n 40n\n\
.end\n",
&["v(x)", "v(z)"],223,&[(55,8.117990012002745e-09,&[0.12409730802250735, 1.5059027244709409]), (111,1.9317990012002716e-08,&[0.1308801966533594, 3.180200379445183]), (167,2.916925283210598e-08,&[3.4946792400436566, 1.7745839606352352]), (222,4e-08,&[3.9708606924716165, 0.11757492770897493])]),
("heated step with dtemp, whose ambient stays at the circuit temperature\n\
m1 d g 0 tj tc mm thermal dtemp=30\n\
.model mm vdmos(nchan vto=3 kp=10 rd=20m rs=5m rg=2 rb=5m rthjc=1 rthca=20 cthj=5m mu=-1.3 tcvth=-5m cgs=1n cgdmin=20p cgdmax=1n cjo=500p tt=50n)\n\
vd vdd 0 20\n\
r1 vdd d 5\n\
vg g 0 pulse(0 10 1m 1u 1u 5m 10m)\n\
.tran 50u 20m\n\
.end\n",
&["v(d)", "v(tj)", "v(tc)"],505,&[(126,0.005054031247409803,&[0.1562672218483543, 27.49354706966911, 27.47004482825629]), (252,0.00968038142481413,&[20.000000068462857, 27.585423490043645, 27.557546180993945]), (378,0.015435404715700603,&[0.1565395939839929, 28.093725635143553, 28.041643462041478]), (504,0.02,&[19.999999933612433, 28.11480261464359, 28.061716775851036])]),
("off VDMOS with ic\n\
vin in 0 pulse(0 5 20n 10n 10n 150n 400n)\n\
rg in g 50\n\
vdd dd 0 5\n\
rl dd d 100\n\
m1 d g 0 nv icvds=3 icvgs=4 off\n\
c1 d 0 20p ic=1\n\
.model nv vdmos nchan vto=2 kp=5 rd=50m rs=20m rg=2 cgdmax=200p cgdmin=20p cgs=300p cjo=200p is=1p rb=20m tt=20n\n\
.tran 2n 0.5u uic\n\
.end\n",
&["v(d)", "v(g)"],298,&[(74,9.315923575416804e-08,&[0.007776854720036573, 4.5808065268183515]), (149,2.3099999999999986e-07,&[2.454557664439822, 1.186401759535681]), (223,3.7899999999999925e-07,&[4.999590975902146, 0.0006346631857774991]), (297,5e-07,&[0.007684386931798558, 4.652722065685482])]),
("off level 1 with ic\n\
vin in 0 pulse(0 5 20n 10n 10n 150n 400n)\n\
rg in g 50\n\
vdd dd 0 5\n\
rl dd d 100\n\
m1 d g 0 0 n1 w=20u l=1u off ic=3,4,0\n\
c1 d 0 20p ic=1\n\
.model n1 nmos level=1 vto=1 kp=1m cgso=1n cgdo=1n cbd=10p cbs=10p rd=5 rs=5\n\
.tran 2n 0.5u uic\n\
.end\n",
&["v(d)", "v(g)"],286,&[(71,1.0100000000000007e-07,&[0.9753888164422547, 5.00000841731507]), (143,2.3169902934717e-07,&[4.999998107060069, -1.472801340628896e-05]), (214,3.736990293471694e-07,&[5.000000200950858, 1.071330155841997e-05]), (285,5e-07,&[0.97538895208047, 5.000008391865134])]),
("off level 3 with ic\n\
vin in 0 pulse(0 5 20n 10n 10n 150n 400n)\n\
rg in g 50\n\
vdd dd 0 5\n\
rl dd d 100\n\
m1 d g 0 0 n3 w=50u l=1u off ic=3,4,-1\n\
c1 d 0 20p ic=1\n\
.model n3 nmos level=3 vto=1 kp=100u cgso=1n cgdo=1n cbd=10p cbs=10p\n\
.tran 2n 0.5u uic\n\
.end\n",
&["v(d)", "v(g)"],293,&[(73,9.700000000000006e-08,&[2.000000207734408, 5.000045856522735]), (146,2.264707120457602e-07,&[5.000000321960934, 0.0001626605119133366]), (219,3.7247071204575957e-07,&[4.999999853630029, -6.915742884221199e-05]), (292,5e-07,&[2.000000203145621, 5.000044845063554])]),
("off BSIM4 with ic\n\
vin in 0 pulse(0 5 20n 10n 10n 150n 400n)\n\
rg in g 50\n\
vdd dd 0 5\n\
rl dd d 100\n\
m1 d g 0 0 b4 w=50u l=1u off ic=3,4,0\n\
c1 d 0 20p ic=1\n\
.model b4 nmos level=54 version=4.8.3 toxe=5n\n\
.tran 2n 0.5u uic\n\
.end\n",
&["v(d)", "v(g)"],292,&[(73,9.685153161966324e-08,&[1.226875683373526, 5.000208672893354]), (146,2.2626252835673362e-07,&[5.000000430226151, 0.00024410864982330784]), (219,3.72262528356733e-07,&[4.999999859051225, -7.447670942348737e-05]), (291,5e-07,&[1.2268755843818309, 5.000202684240131])]),
];

/// Transistors with gate, body and contact networks, tunnelling currents or a
/// charge deficit.
const BSIM_NETWORKS: &[Case] = &[
("five stage ring\n\
vdd dd 0 pwl(0 0 0.1n 1.2)\n\
mp0 n1 n0 dd dd p w=2u l=0.1u ad=1p as=1p pd=5u ps=5u\n\
mn0 n1 n0 0 0 n w=1u l=0.1u ad=.5p as=.5p pd=3u ps=3u\n\
c0 n0 0 2f\n\
mp1 n2 n1 dd dd p w=2u l=0.1u ad=1p as=1p pd=5u ps=5u\n\
mn1 n2 n1 0 0 n w=1u l=0.1u ad=.5p as=.5p pd=3u ps=3u\n\
c1 n1 0 2f\n\
mp2 n3 n2 dd dd p w=2u l=0.1u ad=1p as=1p pd=5u ps=5u\n\
mn2 n3 n2 0 0 n w=1u l=0.1u ad=.5p as=.5p pd=3u ps=3u\n\
c2 n2 0 2f\n\
mp3 n4 n3 dd dd p w=2u l=0.1u ad=1p as=1p pd=5u ps=5u\n\
mn3 n4 n3 0 0 n w=1u l=0.1u ad=.5p as=.5p pd=3u ps=3u\n\
c3 n3 0 2f\n\
mp4 n0 n4 dd dd p w=2u l=0.1u ad=1p as=1p pd=5u ps=5u\n\
mn4 n0 n4 0 0 n w=1u l=0.1u ad=.5p as=.5p pd=3u ps=3u\n\
c4 n4 0 2f\n\
.model n nmos level=54 version=4.8.3 rgatemod=3 rshg=5 rbodymod=1 rdsmod=1 rdsw=200 rdw=100 rsw=100 prwg=0.1 rsh=5 igcmod=1 igbmod=1 toxe=3n\n\
.model p pmos level=54 version=4.8.3 rgatemod=3 rshg=5 rbodymod=1 rdsmod=1 rdsw=200 rdw=100 rsw=100 prwg=0.1 rsh=5 igcmod=1 igbmod=1 toxe=3n\n\
.ic v(n0)=0.1\n\
.tran 5p 2n\n\
.end\n",
&["v(n0)", "v(n1)", "v(n2)"],411,&[(102,4.6249999999999944e-10,&[0.022944611094086118, 1.1151302771088698, 0.5654648835726418]), (205,9.774999999999987e-10,&[1.1795144727232467, -0.005686215738534547, 1.182010909513397]), (308,1.4925000000000076e-09,&[1.1411513576233985, 0.39051014390297967, 0.08371719894570102]), (410,2e-09,&[-0.006003179597884642, 1.182182583512479, 0.08627421909707829])]),
("pass gate through both directions\n\
vc c 0 pulse(0 1.2 1n 0.2n 0.2n 6n 12n)\n\
vb cb 0 pulse(1.2 0 1n 0.2n 0.2n 6n 12n)\n\
va a 0 sin(0.6 0.6 100meg)\n\
vdd d 0 1.2\n\
m1 a c b 0 n w=1u l=0.1u ad=1p as=1p pd=4u ps=4u\n\
m2 a cb b d p w=2u l=0.1u ad=2p as=2p pd=6u ps=6u\n\
c1 b 0 50f\n\
r1 b 0 100k\n\
.model n nmos level=54 version=4.8.3 rgatemod=3 rshg=5 rbodymod=1 rdsmod=1 rdsw=200 rdw=100 rsw=100 prwg=0.1 rsh=5 igcmod=1 igbmod=1 toxe=3n\n\
.model p pmos level=54 version=4.8.3 rgatemod=3 rshg=5 rbodymod=1 rdsmod=1 rdsw=200 rdw=100 rsw=100 prwg=0.1 rsh=5 igcmod=1 igbmod=1 toxe=3n\n\
.tran 0.1n 30n\n\
.end\n",
&["v(a)", "v(b)"],343,&[(85,7.102574292031738e-09,&[0.018609513774916375, 0.02119648600210464]), (171,1.4395285809779546e-08,&[0.8225261663342952, 0.8310595316522746]), (257,2.2350000000000028e-08,&[1.1973371787618492, 0.19722347446756694]), (342,3.0000000000000004e-08,&[0.6000000000000018, 0.5807719194262336])]),
("pass gate with charge deficit\n\
vc c 0 pulse(0 1.2 1n 0.2n 0.2n 6n 12n)\n\
vb cb 0 pulse(1.2 0 1n 0.2n 0.2n 6n 12n)\n\
va a 0 sin(0.6 0.6 100meg)\n\
vdd d 0 1.2\n\
m1 a c b 0 n w=1u l=1u trnqsmod=1 ad=1p as=1p pd=4u ps=4u\n\
m2 a cb b d p w=2u l=1u trnqsmod=1 ad=2p as=2p pd=6u ps=6u\n\
c1 b 0 50f\n\
r1 b 0 100k\n\
.model n nmos level=54 version=4.8.3 \n\
.model p pmos level=54 version=4.8.3 \n\
.tran 0.1n 30n\n\
.end\n",
&["v(a)", "v(b)"],341,&[(85,7.128357861641295e-09,&[0.01628383171399006, 0.034363833293027765]), (170,1.4250288763082505e-08,&[0.8722972993949583, 0.9054232139948919]), (255,2.2150000000000026e-08,&[1.1855500571632507, 0.1436245676541309]), (340,3.0000000000000004e-08,&[0.6000000000000018, 0.485832390090212])]),
("BSIM3 inverter chain with nqsmod from uic\n\
vdd dd 0 2.5\n\
vin in 0 pulse(0 2.5 0.2n 0.05n 0.05n 1n 2.2n)\n\
mp1 a in dd dd p w=2u l=0.2u ad=1p as=1p pd=5u ps=5u nqsmod=1\n\
mn1 a in 0 0 n w=1u l=0.2u ad=0.5p as=0.5p pd=3u ps=3u nqsmod=1\n\
c1 a 0 5f\n\
mp2 b a dd dd p w=2u l=0.2u ad=1p as=1p pd=5u ps=5u nqsmod=1\n\
mn2 b a 0 0 n w=1u l=0.2u ad=0.5p as=0.5p pd=3u ps=3u nqsmod=1\n\
c2 b 0 5f\n\
* pass gate for reversal\n\
mn3 b dd c 0 n w=1u l=0.2u ad=0.5p as=0.5p pd=3u ps=3u nqsmod=1\n\
c3 c 0 20f\n\
.model n nmos level=8 version=3.3.0\n\
.model p pmos level=8 version=3.3.0\n\
.tran 10p 4n uic\n\
.end\n",
&["v(a)", "v(b)", "v(c)"],439,&[(109,8.949999999999989e-10,&[0.38357429552803146, 0.3850993580331626, 0.14486067127772354]), (219,1.9349999999999996e-09,&[1.4572240525238414, 0.9352662342920297, 0.1873924660358965]), (329,2.9750000000000093e-09,&[1.032668207373639, 0.845492537244229, 0.2102654697456664]), (438,4e-09,&[1.3767358292679455, 0.884261319658145, 0.2215770648865787])]),
("body diodes conduct\n\
vdd dd 0 1.2\n\
vin in 0 pulse(-1 2 0.2n 0.1n 0.1n 1n 2.5n)\n\
rin in s 200\n\
m1 dd g s 0 n w=5u l=0.1u ad=3p as=3p pd=10u ps=10u\n\
vg g 0 0.8\n\
.model n nmos level=54 version=4.8.3 rgatemod=3 rshg=5 rbodymod=1 rdsmod=1 rdsw=200 rdw=100 rsw=100 prwg=0.1 rsh=5 igcmod=1 igbmod=1 toxe=3n\n\
.model p pmos level=54 version=4.8.3 rgatemod=3 rshg=5 rbodymod=1 rdsmod=1 rdsw=200 rdw=100 rsw=100 prwg=0.1 rsh=5 igcmod=1 igbmod=1 toxe=3n\n\
.tran 10p 5n\n\
.end\n",
&["v(s)"],532,&[(30,2.07e-10,&[-0.18912981963944372]), (292,2.7070000000000003e-09,&[-0.18912981408748386]), (531,5e-09,&[-0.27461202831520604])]),
("inverter chain with networks, tunnelling and gidl\n\
vdd dd 0 1.2\n\
vin in 0 pulse(0 1.2 0.2n 0.05n 0.05n 1n 2.2n)\n\
mp1 a in dd dd p w=2u l=0.2u ad=1p as=1p pd=5u ps=5u \n\
mn1 a in 0 0 n w=1u l=0.2u ad=0.5p as=0.5p pd=3u ps=3u \n\
c1 a 0 5f\n\
mp2 b a dd dd p w=2u l=0.2u ad=1p as=1p pd=5u ps=5u \n\
mn2 b a 0 0 n w=1u l=0.2u ad=0.5p as=0.5p pd=3u ps=3u \n\
c2 b 0 5f\n\
* pass gate for reversal\n\
mn3 b dd c 0 n w=1u l=0.2u ad=0.5p as=0.5p pd=3u ps=3u \n\
c3 c 0 20f\n\
.model n nmos level=54 version=4.8.3 rgatemod=3 rshg=5 rbodymod=1 rdsmod=1 rdsw=200 igcmod=1 igbmod=1 toxe=2n agidl=1e-10 alpha0=1e-7 beta0=20\n\
.model p pmos level=54 version=4.8.3 rgatemod=3 rshg=5 rbodymod=1 rdsmod=1 rdsw=200 igcmod=1 igbmod=1 toxe=2n agidl=1e-10 alpha0=1e-7 beta0=20\n\
.tran 10p 4n \n\
.end\n",
&["v(a)", "v(b)", "v(c)"],432,&[(108,9.549999999999987e-10,&[0.6374516436471884, -0.5373572038441338, -0.5373406891363808]), (216,1.9750000000000003e-09,&[1.1999917045779398, 6.600272950701117e-06, 6.656972590277031e-06]), (324,2.9950000000000096e-09,&[0.6374508638913376, -0.5373575307336468, -0.5373406893112934]), (431,4e-09,&[1.199993611526686, 6.596073511239209e-06, 6.758803768570923e-06])]),
("inverter chain with networks, tunnelling and gidl from uic\n\
vdd dd 0 1.2\n\
vin in 0 pulse(0 1.2 0.2n 0.05n 0.05n 1n 2.2n)\n\
mp1 a in dd dd p w=2u l=0.2u ad=1p as=1p pd=5u ps=5u \n\
mn1 a in 0 0 n w=1u l=0.2u ad=0.5p as=0.5p pd=3u ps=3u \n\
c1 a 0 5f\n\
mp2 b a dd dd p w=2u l=0.2u ad=1p as=1p pd=5u ps=5u \n\
mn2 b a 0 0 n w=1u l=0.2u ad=0.5p as=0.5p pd=3u ps=3u \n\
c2 b 0 5f\n\
* pass gate for reversal\n\
mn3 b dd c 0 n w=1u l=0.2u ad=0.5p as=0.5p pd=3u ps=3u \n\
c3 c 0 20f\n\
.model n nmos level=54 version=4.8.3 rgatemod=3 rshg=5 rbodymod=1 rdsmod=1 rdsw=200 igcmod=1 igbmod=1 toxe=2n agidl=1e-10 alpha0=1e-7 beta0=20\n\
.model p pmos level=54 version=4.8.3 rgatemod=3 rshg=5 rbodymod=1 rdsmod=1 rdsw=200 igcmod=1 igbmod=1 toxe=2n agidl=1e-10 alpha0=1e-7 beta0=20\n\
.tran 10p 4n uic\n\
.end\n",
&["v(a)", "v(b)", "v(c)"],440,&[(110,8.949999999999989e-10,&[-6.057621401508872e-05, 1.2429139749765812, 0.9481488266079092]), (220,1.9349999999999996e-09,&[1.1999867498129304, 2.2679770152769606e-05, 6.977286509173517e-06]), (330,2.9750000000000093e-09,&[0.6374506968961025, -0.5373575903204861, -0.5373406866716549]), (439,4e-09,&[1.1999936115267997, 6.596073151209197e-06, 6.758803693925435e-06])]),
("inverter chain with igcmod 2 and igbmod 1 tunnelling\n\
vdd dd 0 1.2\n\
vin in 0 pulse(0 1.2 0.2n 0.05n 0.05n 1n 2.2n)\n\
mp1 a in dd dd p w=2u l=0.2u ad=1p as=1p pd=5u ps=5u \n\
mn1 a in 0 0 n w=1u l=0.2u ad=0.5p as=0.5p pd=3u ps=3u \n\
c1 a 0 5f\n\
mp2 b a dd dd p w=2u l=0.2u ad=1p as=1p pd=5u ps=5u \n\
mn2 b a 0 0 n w=1u l=0.2u ad=0.5p as=0.5p pd=3u ps=3u \n\
c2 b 0 5f\n\
* pass gate for reversal\n\
mn3 b dd c 0 n w=1u l=0.2u ad=0.5p as=0.5p pd=3u ps=3u \n\
c3 c 0 20f\n\
.model n nmos level=54 version=4.8.3 igcmod=2 igbmod=1 toxe=2n\n\
.model p pmos level=54 version=4.8.3 igcmod=2 igbmod=1 toxe=2n\n\
.tran 10p 4n \n\
.end\n",
&["v(a)", "v(b)", "v(c)"],446,&[(111,9.137367379585804e-10,&[-0.0008120494479555429, 1.2274366504501977, 0.98759956008388]), (223,1.9750000000000003e-09,&[1.1999921930537385, 6.80069009079545e-06, 6.875558761129855e-06]), (334,2.9537367379585916e-09,&[-0.005806570242173348, 1.315109076105293, 0.9762862213728868]), (445,4e-09,&[1.199992183225938, 6.8394013474468616e-06, 6.939057737934757e-06])]),
("uic from the card\n\
vdd dd 0 1.2\n\
rl dd a 5k\n\
m1 a g 0 b n w=1u l=0.1u ic=0.6,0.5,-0.2 m=2 nf=2\n\
vg g 0 sin(0.6 0.6 1g)\n\
vb b 0 -0.2\n\
c1 a 0 10f\n\
.model n nmos level=54 version=4.8.3 rgatemod=3 rshg=5 rbodymod=1 rdsmod=1 rdsw=200 rdw=100 rsw=100 prwg=0.1 rsh=5 igcmod=1 igbmod=1 toxe=3n\n\
.model p pmos level=54 version=4.8.3 rgatemod=3 rshg=5 rbodymod=1 rdsmod=1 rdsw=200 rdw=100 rsw=100 prwg=0.1 rsh=5 igcmod=1 igbmod=1 toxe=3n\n\
.tran 10p 3n uic\n\
.end\n",
&["v(a)", "v(m1#gate)"],312,&[(78,6.757295924004488e-10,&[1.066503058065707, 0.06439785629576815]), (156,1.4557295924004462e-09,&[0.09481042403455742, 0.7650046005949835]), (234,2.2357295924004514e-09,&[0.05714298894284195, 1.1975716619847567]), (311,3.0000000000000004e-09,&[0.7333239094093097, 0.5996940106287919])]),
("inverter chain with contact resistances from uic\n\
vdd dd 0 1.2\n\
vin in 0 pulse(0 1.2 0.2n 0.05n 0.05n 1n 2.2n)\n\
mp1 a in dd dd p w=2u l=0.2u ad=1p as=1p pd=5u ps=5u \n\
mn1 a in 0 0 n w=1u l=0.2u ad=0.5p as=0.5p pd=3u ps=3u \n\
c1 a 0 5f\n\
mp2 b a dd dd p w=2u l=0.2u ad=1p as=1p pd=5u ps=5u \n\
mn2 b a 0 0 n w=1u l=0.2u ad=0.5p as=0.5p pd=3u ps=3u \n\
c2 b 0 5f\n\
* pass gate for reversal\n\
mn3 b dd c 0 n w=1u l=0.2u ad=0.5p as=0.5p pd=3u ps=3u \n\
c3 c 0 20f\n\
.model n nmos level=54 version=4.8.3 rdsmod=1 rdsw=100 rdw=100 rsw=100 prwg=0.1 prwb=0.1 rsh=5\n\
.model p pmos level=54 version=4.8.3 rdsmod=1 rdsw=100 rdw=100 rsw=100 prwg=0.1 prwb=0.1 rsh=5\n\
.tran 10p 4n uic\n\
.end\n",
&["v(a)", "v(b)", "v(c)"],440,&[(110,8.949999999999989e-10,&[1.4093085544480966e-05, 1.1984965738326168, 0.7882347998805292]), (220,1.9349999999999996e-09,&[1.1999966248443825, -4.221495405097205e-07, 2.688894608832395e-06]), (330,2.9750000000000093e-09,&[2.86898288985038e-05, 1.1978492377901548, 0.7763172943379728]), (439,4e-09,&[1.2000003091320413, 3.757895122282128e-05, 5.6199358859630876e-05])]),
("inverter chain with charge deficit and networks from uic\n\
vdd dd 0 1.2\n\
vin in 0 pulse(0 1.2 0.2n 0.05n 0.05n 1n 2.2n)\n\
mp1 a in dd dd p w=2u l=0.2u ad=1p as=1p pd=5u ps=5u \n\
mn1 a in 0 0 n w=1u l=0.2u ad=0.5p as=0.5p pd=3u ps=3u \n\
c1 a 0 5f\n\
mp2 b a dd dd p w=2u l=0.2u ad=1p as=1p pd=5u ps=5u \n\
mn2 b a 0 0 n w=1u l=0.2u ad=0.5p as=0.5p pd=3u ps=3u \n\
c2 b 0 5f\n\
* pass gate for reversal\n\
mn3 b dd c 0 n w=1u l=0.2u ad=0.5p as=0.5p pd=3u ps=3u \n\
c3 c 0 20f\n\
.model n nmos level=54 version=4.8.3 trnqsmod=1 rgatemod=3 rshg=5 rbodymod=1\n\
.model p pmos level=54 version=4.8.3 trnqsmod=1 rgatemod=3 rshg=5 rbodymod=1\n\
.tran 10p 4n uic\n\
.end\n",
&["v(a)", "v(b)", "v(c)"],439,&[(109,8.949999999999989e-10,&[1.62397052584657e-05, 1.1985828523957447, 0.7893350247215022]), (219,1.9349999999999996e-09,&[1.1999987684561944, -1.0118991682037508e-06, 8.405381867682114e-07]), (329,2.9750000000000093e-09,&[3.280392703704921e-05, 1.1979794006321878, 0.7775705321182692]), (438,4e-09,&[1.1999982246917291, 1.5896588369011784e-05, 2.2736440702069358e-05])]),
];

/// Operating points with transistors and diodes that start `off`, and with a
/// level 2 transistor below its threshold.
const POINTS: &[(&str, &[(&str, f64)])] = &[
    (
        "devices that start off\n\
vdd d 0 10\n\
r4 d b 4.7k\n\
r5 d c 4.7k\n\
r6 b e 47k\n\
r7 c f 47k\n\
q1 b f 0 nq\n\
q2 c e 0 nq off\n\
r8 d h 10k\n\
d1 h 0 dm off\n\
m1 k h l 0 nm w=10u l=2u off\n\
r9 d k 10k\n\
r10 l 0 1k\n\
.model nj njf vto=-2 beta=1m lambda=0.01\n\
.model nq npn is=1e-15 bf=100\n\
.model dm d is=1e-14 rs=1\n\
.model nm nmos level=2 vto=0.5 kp=50u gamma=0.4\n\
.op\n\
.end\n",
        &[
            ("v(d)", 10.0),
            ("v(b)", 1.5647202729104137),
            ("v(c)", 1.564720272910346),
            ("v(e)", 0.7295440683869947),
            ("v(f)", 0.7295440683869945),
            ("v(h)", 0.6543022127267637),
            ("v(k)", 9.977066249691733),
            ("v(l)", 0.0022933650406185124),
        ],
    ),
    (
        "j off\n\
vdd d 0 10\n\
rd d a 1k\n\
j1 a g s nj off\n\
rs s 0 100\n\
rg g 0 1meg\n\
j2 a2 g2 0 nj\n\
r2 d a2 2k\n\
r3 g2 0 1k\n\
.model nj njf vto=-2 beta=1m lambda=0.01\n\
.op\n\
.end\n",
        &[
            ("v(d)", 10.0),
            ("v(a)", 6.939975652651761),
            ("v(g)", 7.265955435663793e-06),
            ("v(s)", 0.30600243400822846),
            ("v(a2)", 1.8793257920821298),
            ("v(g2)", 1.8893257525295283e-09),
        ],
    ),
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
    compare(TRANSIENTS);
}

#[test]
fn bsim_networks_take_the_steps_of_ngspice() {
    compare(BSIM_NETWORKS);
}

fn compare(cases: &[Case]) {
    for (deck, nodes, count, points) in cases {
        let title = deck.lines().next().unwrap();
        let plot = sim(deck);
        assert_eq!(plot.x.len(), *count, "{title}");
        for (at, time, values) in *points {
            assert!((plot.x[*at] / time - 1.).abs() < 1e-8, "{title}: {at}");
            for (node, want) in nodes.iter().zip(*values) {
                let got = signal(&plot, node)[*at];
                assert!(
                    (got - want).abs() < 1e-7,
                    "{title}: {node} {at} {got} {want}"
                );
            }
        }
    }
}

#[test]
fn devices_that_start_off_reach_the_point_of_ngspice() {
    for (deck, values) in POINTS {
        let plot = sim(deck);
        for (node, want) in *values {
            let got = signal(&plot, node)[0];
            assert!((got - want).abs() < 1e-9, "{node}: {got} {want}");
        }
    }
}
