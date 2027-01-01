# Verification results

> Record of the Rust Engine, 0.1 to 0.5.1. Its commands and measurements do not apply to 0.7.0. [Overview](README.md)

## G8c — Production 4-bit qualification

The user froze schema 8 in `1089f08`. The transcription test checks
all 78 4-bit entries against R3 and the SHA-256 of the entire schema 7
text after removing the schema 8 additions. Pooled fixed-input ceilings
and the image protocol gate 4-bit on both models. Per-fixture free-running
ceilings are diagnostic.

The reference M5 Pro, 64 GiB, macOS 27.2.1, used the pinned MLX 0.32.2
and `lockf -k "$RESUT_GPU_LOCK"` for every Metal command. The new
`mlx-affine-q4` revision 1 stores were converted offline from the pinned
original assets. Both models use the same production affine loader and
linear as 8-bit, with eight logical codes per U32 word. The synthetic
Metal probe reproduced the R3 word `0x02579bef`, scale −0.875 and
offset 7, and passed the constant-group checks.
[Format and serving contract](../adr/0020-4-bit-qualification.md).

| Model | BF16 converted bytes | 8-bit converted bytes | 4-bit converted bytes | 4-bit total store bytes |
| --- | ---: | ---: | ---: | ---: |
| Klein | 14,078,577,094 | 10,628,134,086 | 8,787,883,078 | 24,768,014,823 |
| Z-Image | 20,252,118,470 | 14,494,015,110 | 11,422,997,382 | 44,271,302,915 |

Sizes are logical verified asset bytes. The 4-bit conversion reduced
converted bytes by 37.6% for Klein and 43.6% for Z-Image versus BF16,
and by 17.3% and 21.2% versus 8-bit. APFS clones can share original blocks.

### Paired numerical and image checks

The reference runs use each fixture's exact serialized noise, geometry,
prompt, schedule and dtype boundaries. Free-running runs advance their own
trajectories. Fixed-input runs apply both modes to the same G3a BF16
boundary inputs. Text conditioning was exact. The fixed scheduler and VAE
outputs were exact, and the final Z-Image Euler update preserved the
input bits in both modes.

| Model | Fixed gates passed | Closest fixed gate | Largest free-running ratio |
| --- | ---: | --- | --- |
| Klein | 120 / 120 | Pitcher `denoiser_02` max absolute, 3.140625 / 3.459 (0.9080×) | Boat `denoiser_03` max absolute, 0.8970× |
| Z-Image | 135 / 135 | Pitcher `denoiser_00` max absolute, 7.375 / 8.907 (0.8280×) | Boat `scheduler_00` max absolute, 0.9222× |

The 255 numeric free-running diagnostics also stayed within their R3
ceilings. All 12 PNGs passed R3 step 1. The decoder verified RGB8,
requested dimensions and exact samples against the finite, normalized,
nonconstant RGB tensors. All six BF16 image digests matched the paired
G8b controls. The randomized blind index (local `build/g8c-blind-review/index.json`)
contains prompt, dimensions, image filename and SHA-256. The mode key
is stored separately. The independent reviewer passed all six
BF16/4-bit pairs against R3 steps 2–3. The boat and pear pairs were
practically identical. Both 4-bit pitcher images changed composition,
retained every prompt element and showed no artifacts. The review was
partially blinded because the reviewer knew several BF16 hashes from G8b.
Raw conversion, acceptance and measurement receipts are in
`build/g8c-checks/`.

<details>
<summary>All 750 observed metric values</summary>

Tuple order is maximum absolute error, RMSE, cosine distance, maximum
channel-relative L₂ and p99 channel-relative L₂. Free-running ratios use
the R3 diagnostic ceilings. “Exact” identifies zero error with a zero
ceiling. A dash identifies a stage without a numeric free-running ceiling.

**Klein, pear**

| Comparison | Stage | Observed tuple | Observed / diagnostic ceiling |
| --- | --- | --- | --- |
| Free | `denoiser_00` | 1.39843750000000e0 / 1.70777471042677e-1 / 6.21144503794036e-3 / 1.51391042605670e-1 / 1.46589099233097e-1 | 6.75247464992757e-01 / 7.37062887538528e-01 / 6.80706305527711e-01 / 7.33483733554603e-01 / 7.45621054084929e-01 |
| Free | `denoiser_01` | 2.89599609375 / 0.3013669565525629 / 0.034701290519117745 / 0.44528431621749853 / 0.4197110546217612 | — |
| Free | `denoiser_02` | 3.96875000000000e0 / 3.78515259584452e-1 / 4.97359317514020e-2 / 4.58934847539936e-1 / 4.47876624785865e-1 | 8.21687370600414e-01 / 7.31006681314121e-01 / 6.68403867106598e-01 / 7.19559183976068e-01 / 7.16373360182126e-01 |
| Free | `denoiser_03` | 3.39379882812500e0 / 3.95516401862022e-1 / 5.44218230052312e-2 / 4.77183829892129e-1 / 4.48678192333348e-1 | 7.13582596325694e-01 / 7.26651482384755e-01 / 6.58939617450432e-01 / 7.10517912287268e-01 / 6.73185584896246e-01 |
| Free | `final_image` | 0.75390625 / 0.08488336559099093 / 0.006641203503420456 / 0.1335440567276656 / 0.13301345778722168 | — |
| Free | `scheduler_00` | 6.25000000000000e-2 / 7.93304448619701e-3 / 3.46196279847888e-5 / 1.31928663891640e-2 / 1.13529505532937e-2 | 6.73636559603363e-01 / 7.42099577754631e-01 / 6.88399840620179e-01 / 7.34569398060356e-01 / 7.18086689012884e-01 |
| Free | `scheduler_01` | 0.25390625 / 0.027341418036441342 / 0.00046402301266690316 / 0.05043303202621835 / 0.04557774239841695 | — |
| Free | `scheduler_02` | 8.86718750000000e-1 / 8.54129128925089e-2 / 5.83803194746146e-3 / 1.65839177642427e-1 / 1.59602202424120e-1 | 7.59827549271637e-01 / 7.21392845375920e-01 / 6.50042528388983e-01 / 6.88129367810901e-01 / 7.19252827508427e-01 |
| Free | `scheduler_03` | 3.25390625000000e0 / 3.52724591745885e-1 / 7.30802326566349e-2 / 5.70749199290326e-1 / 5.62477601549818e-1 | 7.27455007824726e-01 / 7.24131783506231e-01 / 6.52502077291383e-01 / 7.07511093703144e-01 / 7.11726688029632e-01 |
| Free | `text_encoder` | 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 | exact / exact / exact / exact / exact |
| Free | `vae_decode` | 1.50781250000000e0 / 1.69793509384052e-1 / 4.25218229365008e-2 / 3.06740759510494e-1 / 3.06246242932584e-1 | 7.97784391534392e-01 / 7.14018121884155e-01 / 6.46326538022508e-01 / 7.15513784722403e-01 / 7.15863120459523e-01 |
| Fixed | `denoiser_00` | 1.55468750000000e0 / 1.79839297792306e-1 / 6.87117030401097e-3 / 1.61172696726816e-1 / 1.55138398265378e-1 | — |
| Fixed | `denoiser_02` | 9.59960937500000e-1 / 1.09546596723987e-1 / 4.16242423865265e-3 / 1.39168722666451e-1 / 1.30675863731032e-1 | — |
| Fixed | `denoiser_03` | 8.76953125000000e-1 / 1.03609453895717e-1 / 3.76147054810505e-3 / 1.25042470815945e-1 / 1.18600000413656e-1 | — |
| Fixed | `scheduler_00` | 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 | — |
| Fixed | `scheduler_02` | 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 | — |
| Fixed | `scheduler_03` | 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 | — |
| Fixed | `text_encoder` | 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 | — |
| Fixed | `vae_decode` | 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 | — |

**Klein, boat**

| Comparison | Stage | Observed tuple | Observed / diagnostic ceiling |
| --- | --- | --- | --- |
| Free | `denoiser_00` | 1.64453125000000e0 / 1.52990423297657e-1 / 6.20961075246895e-3 / 2.70027889998727e-1 / 1.96659215486400e-1 | 7.25741946160635e-01 / 7.42671957755617e-01 / 6.90417028293190e-01 / 8.16534290894246e-01 / 8.24221355768650e-01 |
| Free | `denoiser_01` | 2.3046875 / 0.1833243084315108 / 0.014649647855752068 / 0.24162029743494862 / 0.23237357525275404 | — |
| Free | `denoiser_02` | 2.74218750000000e0 / 2.23606976194933e-1 / 1.94565662164791e-2 / 2.92854964278921e-1 / 2.81659067530734e-1 | 7.58767985611511e-01 / 7.84585881385730e-01 / 7.74236618244294e-01 / 7.76597624712068e-01 / 7.71246077575942e-01 |
| Free | `denoiser_03` | 3.28125000000000e0 / 2.82225119919112e-1 / 2.98641355368894e-2 / 4.31351601438963e-1 / 4.10831761029870e-1 | 8.97006560962274e-01 / 7.86142395317861e-01 / 7.75087867554877e-01 / 8.27294977826933e-01 / 8.01153980167453e-01 |
| Free | `final_image` | 0.7265625 / 0.04259379655468534 / 0.002367550222836745 / 0.07623013170812211 / 0.07612961872956761 | — |
| Free | `scheduler_00` | 7.03125000000000e-2 / 7.13786981942755e-3 / 2.73470369029916e-5 / 1.19372467346676e-2 / 1.06544086986179e-2 | 6.54069767441861e-01 / 7.45703073488043e-01 / 6.95145828749151e-01 / 7.78177753237784e-01 / 7.07934132798532e-01 |
| Free | `scheduler_01` | 0.1953125 / 0.01794071314905655 / 0.00019485006115804726 / 0.02980127735580504 / 0.027746169375674454 | — |
| Free | `scheduler_02` | 6.17187500000000e-1 / 4.93711139203481e-2 / 1.89301818309284e-3 / 9.59366544325584e-2 / 9.10657569547678e-2 | 7.22279110590989e-01 / 7.75909381115010e-01 / 7.52391964663291e-01 / 7.06455481830327e-01 / 7.51988083854400e-01 |
| Free | `scheduler_03` | 2.55859375000000e0 / 2.31668510214099e-1 / 3.34400459574259e-2 / 4.23541264452610e-1 / 4.07524977366018e-1 | 7.43777252906977e-01 / 7.80554279697099e-01 / 7.62948801218934e-01 / 8.22250561934789e-01 / 8.33725403776633e-01 |
| Free | `text_encoder` | 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 | exact / exact / exact / exact / exact |
| Free | `vae_decode` | 1.45312500000000e0 / 8.52366845958730e-2 / 1.73419440856998e-2 / 2.11758747375689e-1 / 2.11392989170906e-1 | 8.10895647321429e-01 / 7.68590483281091e-01 / 7.40475836280948e-01 / 8.14456720675727e-01 / 8.13362790192020e-01 |
| Fixed | `denoiser_00` | 1.75781250000000e0 / 1.60498494476882e-1 / 6.87746056531258e-3 / 2.65410708368537e-1 / 1.93753925230432e-1 | — |
| Fixed | `denoiser_02` | 1.04687500000000e0 / 1.34223436204909e-1 / 6.98638854749678e-3 / 2.22854662005556e-1 / 2.14775865767611e-1 | — |
| Fixed | `denoiser_03` | 1.29687500000000e0 / 1.41684033642758e-1 / 7.50257289590872e-3 / 2.53453871835268e-1 / 2.24331187124139e-1 | — |
| Fixed | `scheduler_00` | 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 | — |
| Fixed | `scheduler_02` | 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 | — |
| Fixed | `scheduler_03` | 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 | — |
| Fixed | `text_encoder` | 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 | — |
| Fixed | `vae_decode` | 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 | — |

**Klein, pitcher**

| Comparison | Stage | Observed tuple | Observed / diagnostic ceiling |
| --- | --- | --- | --- |
| Free | `denoiser_00` | 5.25000000000000e0 / 5.47185262291036e-1 / 1.25991466444510e-1 / 8.12304298751513e-1 / 7.84459208507402e-1 | 8.08314087759815e-01 / 7.81804918261232e-01 / 7.69178671822405e-01 / 7.78815243290041e-01 / 7.82112869897709e-01 |
| Free | `denoiser_01` | 5.6953125 / 0.7121208617351806 / 0.23060492381760778 / 0.9901192641501584 / 0.9831873126257623 | — |
| Free | `denoiser_02` | 6.68750000000000e0 / 7.88307166673104e-1 / 2.48424932633151e-1 / 9.87921832414201e-1 / 9.61013845090951e-1 | 8.64576599870717e-01 / 8.03411299096111e-01 / 8.07098546566442e-01 / 8.02536013334038e-01 / 7.98847751530300e-01 |
| Free | `denoiser_03` | 6.59375000000000e0 / 8.48135721204734e-1 / 2.75788813728275e-1 / 1.01233888599956e0 / 1.00650480817424e0 | 7.72463683223993e-01 / 8.02398979380070e-01 / 8.05693291639717e-01 / 7.92747757243195e-01 / 7.95027494608404e-01 |
| Free | `final_image` | 0.955078125 / 0.24190219803620402 / 0.07258888004160635 / 0.41259938150578357 / 0.411783452609905 | — |
| Free | `scheduler_00` | 1.71875000000000e-1 / 1.79891392196158e-2 / 1.71322688849673e-4 / 3.63886730756797e-2 / 3.59118925172593e-2 | 7.99790600279200e-01 / 7.82136487809383e-01 / 7.64492141230134e-01 / 7.91230116888013e-01 / 7.84787860954093e-01 |
| Free | `scheduler_01` | 0.474609375 / 0.052732591732547664 / 0.0015947120328346776 / 0.09680283604306003 / 0.09526661256108795 | — |
| Free | `scheduler_02` | 1.27343750000000e0 / 1.54131145254932e-1 / 1.62275632559882e-2 / 2.82040195397151e-1 / 2.77487811764665e-1 | 7.89973635235732e-01 / 8.01097428559938e-01 / 8.02550111572117e-01 / 7.98528299538932e-01 / 7.97149703431959e-01 |
| Free | `scheduler_03` | 5.98437500000000e0 / 7.87294566548821e-1 / 3.24638522629942e-1 / 1.13613407910163e0 / 1.12615445323022e0 | 7.79621547681084e-01 / 8.01888945354269e-01 / 8.05554646724422e-01 / 7.91179720822862e-01 / 7.93625407491346e-01 |
| Free | `text_encoder` | 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 | exact / exact / exact / exact / exact |
| Free | `vae_decode` | 1.91406250000000e0 / 4.83809478948689e-1 / 2.90160907854788e-1 / 8.66371272250963e-1 / 8.64546260709197e-1 | 7.99858963643962e-01 / 7.95870174286378e-01 / 7.94961391382981e-01 / 7.96297125230664e-01 / 7.96083112991894e-01 |
| Fixed | `denoiser_00` | 5.23437500000000e0 / 5.19531286429712e-1 / 1.13875834850891e-1 / 7.59450253851630e-1 / 7.37418451962416e-1 | — |
| Fixed | `denoiser_02` | 3.14062500000000e0 / 2.03546865223531e-1 / 1.64221365389046e-2 / 2.47267708206537e-1 / 2.38756827650577e-1 | — |
| Fixed | `denoiser_03` | 2.04296875000000e0 / 1.48970443117638e-1 / 8.40078995837312e-3 / 1.91598852668441e-1 / 1.86457306671477e-1 | — |
| Fixed | `scheduler_00` | 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 | — |
| Fixed | `scheduler_02` | 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 | — |
| Fixed | `scheduler_03` | 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 | — |
| Fixed | `text_encoder` | 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 | — |
| Fixed | `vae_decode` | 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 | — |

**Z-Image, pear**

| Comparison | Stage | Observed tuple | Observed / diagnostic ceiling |
| --- | --- | --- | --- |
| Free | `denoiser_00` | 2.85546875000000e0 / 4.50196864962329e-1 / 3.19909134276284e-2 / 3.72548876223023e-1 / 3.69376602409623e-1 | 7.96726771763393e-01 / 7.82270833991884e-01 / 7.63142018788845e-01 / 7.81188668951610e-01 / 7.81088184414513e-01 |
| Free | `denoiser_01` | 4.76953125 / 0.7319510928501572 / 0.10716370979928458 / 0.5885636925136769 / 0.5837391080090223 | — |
| Free | `denoiser_02` | 5.1875 / 0.6709493917098569 / 0.10336668758337975 / 0.5557293639264792 / 0.5508391567529952 | — |
| Free | `denoiser_03` | 4.6015625 / 0.6636089127067234 / 0.10101130782173096 / 0.5583093840939725 / 0.5547945476556189 | — |
| Free | `denoiser_04` | 4.89843750000000e0 / 6.56974516852770e-1 / 1.02825406570361e-1 / 5.49773339658437e-1 / 5.49356990542960e-1 | 7.93654812054439e-01 / 7.19656607353237e-01 / 6.46294195916788e-01 / 7.01509939592238e-01 / 7.02322923220353e-01 |
| Free | `denoiser_05` | 5.0546875 / 0.665236029477682 / 0.1057047064127139 / 0.5540032880639145 / 0.55395693256728 | — |
| Free | `denoiser_06` | 4.71875 / 0.6762841181733789 / 0.11206874325952698 / 0.5683777460211772 / 0.5679016515972594 | — |
| Free | `denoiser_07` | 4.74023437500000e0 / 7.20289168951302e-1 / 1.27312244803862e-1 / 6.07377998049134e-1 / 6.05085106364168e-1 | 7.51344805040418e-01 / 7.29924167968486e-01 / 6.64122299446333e-01 / 7.43515727811402e-01 / 7.42344628099826e-01 |
| Free | `denoiser_08` | 5.69921875 / 0.9314059169742065 / 0.2378333059429586 / 1.1252850611889558 / 1.104235205880685 | — |
| Free | `final_image` | 0.90234375 / 0.1711462413623974 / 0.023790386870877755 / 0.2716601490507424 / 0.27013235447930817 | — |
| Free | `scheduler_00` | 1.29794120788574e-1 / 2.04635011128406e-2 / 2.30432143189407e-4 / 3.86497932407124e-2 / 3.85055611201238e-2 | 7.96282949623153e-01 / 7.82243926331827e-01 / 7.65046956140130e-01 / 7.79072631338690e-01 / 7.79464800002506e-01 |
| Free | `scheduler_01` | 0.29069602489471436 / 0.05238020485045105 / 0.001664462440679193 / 0.10047414520428381 / 0.10023789053580197 | — |
| Free | `scheduler_02` | 0.5021136403083801 / 0.0898464046042018 / 0.005390856257744048 / 0.17240707830699004 / 0.1717749082881957 | — |
| Free | `scheduler_03` | 0.8526159822940826 / 0.13997814163390065 / 0.01435826477916513 / 0.25892523108014553 / 0.25830245321616485 | — |
| Free | `scheduler_04` | 1.37744861841202e0 / 2.05647539874789e-1 / 3.28563116322695e-2 / 3.66103255167219e-1 / 3.64130952205409e-1 | 8.06468746142869e-01 / 7.11583182957747e-01 / 6.33435736114700e-01 / 7.02963239568393e-01 / 7.05133524797461e-01 |
| Free | `scheduler_05` | 2.0995468497276306 / 0.29532883429109197 / 0.06491661252737546 / 0.48785719347109674 / 0.4820826176815853 | — |
| Free | `scheduler_06` | 3.0432968139648438 / 0.4241881269596187 / 0.10362245513925183 / 0.5846680984520984 / 0.5840618190188829 | — |
| Free | `scheduler_07` | 4.20272064208984e0 / 6.26092576803437e-1 / 1.30603229155362e-1 / 8.06748276589593e-1 / 8.04136562904846e-1 | 7.34099675474208e-01 / 7.18902947299847e-01 / 6.45272871320958e-01 / 7.53970351952891e-01 / 7.54349496158392e-01 |
| Free | `scheduler_08` | 4.20272064208984e0 / 6.26092576803437e-1 / 1.30603229155362e-1 / 8.06748276589593e-1 / 8.04136562904846e-1 | 7.34099675474208e-01 / 7.18902947299847e-01 / 6.45272871320958e-01 / 7.53970351952891e-01 / 7.54349496158392e-01 |
| Free | `text_encoder` | 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 | exact / exact / exact / exact / exact |
| Free | `vae_decode` | 1.80468750000000e0 / 3.42300337468763e-1 / 1.26361272100861e-1 / 5.56773409639693e-1 / 5.54832691490821e-1 | 7.61792950612073e-01 / 7.09136808512043e-01 / 6.25241326575265e-01 / 7.19438441193556e-01 / 7.19160974064577e-01 |
| Fixed | `denoiser_00` | 2.87890625000000e0 / 4.64179743508892e-1 / 3.41103571534959e-2 / 3.86153273034096e-1 / 3.82894908965957e-1 | — |
| Fixed | `denoiser_04` | 1.75000000000000e0 / 1.59035871576558e-1 / 5.69469728102190e-3 / 1.82482428248620e-1 / 1.81447496215525e-1 | — |
| Fixed | `denoiser_07` | 9.53125000000000e-1 / 1.04415022424999e-1 / 2.48383890285175e-3 / 1.21494075455042e-1 / 1.19328758822662e-1 | — |
| Fixed | `denoiser_08` | 1.640625 / 0.22843593016934408 / 0.013126763935630281 / 0.32910862000221214 / 0.3247673791045554 | — |
| Fixed | `scheduler_00` | 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 | — |
| Fixed | `scheduler_04` | 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 | — |
| Fixed | `scheduler_07` | 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 | — |
| Fixed | `scheduler_08` | 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 | — |
| Fixed | `text_encoder` | 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 | — |
| Fixed | `vae_decode` | 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 | — |

**Z-Image, boat**

| Comparison | Stage | Observed tuple | Observed / diagnostic ceiling |
| --- | --- | --- | --- |
| Free | `denoiser_00` | 1.69531250000000e0 / 1.71149135195171e-1 / 5.25020418582378e-3 / 1.27648722840682e-1 / 1.27541475146053e-1 | 9.21866503534530e-01 / 8.30821044636752e-01 / 8.71403184369092e-01 / 8.24071806589296e-01 / 8.25511165993871e-01 |
| Free | `denoiser_01` | 2.578125 / 0.25043831102220304 / 0.013487965222996001 / 0.23395441311455728 / 0.23216256222108006 | — |
| Free | `denoiser_02` | 3.0546875 / 0.315802317901419 / 0.02404371051378662 / 0.3561583784758891 / 0.34896256956499805 | — |
| Free | `denoiser_03` | 3.345703125 / 0.37062158655960803 / 0.03276294315891526 / 0.42399308186793133 / 0.4157422707206666 | — |
| Free | `denoiser_04` | 3.98046875000000e0 / 4.12016394937329e-1 / 4.27536106653799e-2 / 4.77593640332426e-1 / 4.65609517365396e-1 | 7.39039871890085e-01 / 7.76949641594058e-01 / 7.54031934133684e-01 / 7.74811227015617e-01 / 7.74724654518130e-01 |
| Free | `denoiser_05` | 3.40625 / 0.41779104812834816 / 0.04523646246723667 / 0.4746205380381353 / 0.46505004913275544 | — |
| Free | `denoiser_06` | 3.29296875 / 0.42490699618224 / 0.047766382913086214 / 0.4974515203589668 / 0.4909939489970384 | — |
| Free | `denoiser_07` | 3.57421875000000e0 / 4.75872076094092e-1 / 6.03754995178412e-2 / 5.54049335637630e-1 / 5.50818702354232e-1 | 7.60795817369093e-01 / 7.81912711294926e-01 / 7.63860064750015e-01 / 7.74136280058167e-01 / 7.73295946025877e-01 |
| Free | `denoiser_08` | 4.828125 / 0.7401406088087706 / 0.1664619527361838 / 1.061719531814278 / 1.050262421821936 | — |
| Free | `final_image` | 0.794921875 / 0.08051814295681506 / 0.007641820837439139 / 0.1315476638742228 / 0.131460487187765 | — |
| Free | `scheduler_00` | 7.70596563816071e-2 / 7.77950880679222e-3 / 3.35377823090788e-5 / 1.32255358009716e-2 / 1.31626377274158e-2 | 9.22207472254752e-01 / 8.31055315328728e-01 / 8.64821617046901e-01 / 8.36529778682581e-01 / 8.36785615220331e-01 |
| Free | `scheduler_01` | 0.14666195213794708 / 0.016427301851445218 / 0.00016575111469885329 / 0.0247118079721005 / 0.02452891094644157 | — |
| Free | `scheduler_02` | 0.28717219829559326 / 0.031102138183441465 / 0.000659483460284882 / 0.04374981988585108 / 0.04358379279011863 | — |
| Free | `scheduler_03` | 0.49134397506713867 / 0.056213473624208046 / 0.002396006350611657 / 0.08106705118015461 / 0.0805531403500704 | — |
| Free | `scheduler_04` | 7.98751831054688e-1 / 9.35187791771654e-2 / 7.17741510040459e-3 / 1.52619925302251e-1 / 1.49658426423821e-1 | 7.59269801382783e-01 / 7.69701886231814e-01 / 7.40397679018423e-01 / 7.65779856007280e-01 / 7.67479109865749e-01 |
| Free | `scheduler_05` | 1.165049210190773 / 0.14662840105777827 / 0.01744692717748475 / 0.2731573084475311 / 0.26644117897879716 | — |
| Free | `scheduler_06` | 1.701169192790985 / 0.22245498020540083 / 0.03204796121232345 / 0.4804223001169407 / 0.4670743677364989 | — |
| Free | `scheduler_07` | 2.73016881942749e0 / 3.46686084096102e-1 / 4.56983467275417e-2 / 7.16088798264611e-1 / 7.05335911033858e-1 | 7.55233421695018e-01 / 7.73680169819464e-01 / 7.47437794038955e-01 / 7.59937173155695e-01 / 7.61208624038267e-01 |
| Free | `scheduler_08` | 2.73016881942749e0 / 3.46686084096102e-1 / 4.56983467275417e-2 / 7.16088798264611e-1 / 7.05335911033858e-1 | 7.55233421695018e-01 / 7.73680169819464e-01 / 7.47437794038955e-01 / 7.59937173155695e-01 / 7.61208624038267e-01 |
| Free | `text_encoder` | 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 | exact / exact / exact / exact / exact |
| Free | `vae_decode` | 1.62890625000000e0 / 1.61071341287343e-1 / 3.39485804974979e-2 / 3.13977437501979e-1 / 3.12651352668919e-1 | 7.86531265089329e-01 / 7.71045195248171e-01 / 7.40911839753337e-01 / 7.82400791183601e-01 / 7.82019391367982e-01 |
| Fixed | `denoiser_00` | 1.56640625000000e0 / 1.64067723360563e-1 / 4.79141413499573e-3 / 1.22174245914786e-1 / 1.22144572494392e-1 | — |
| Fixed | `denoiser_04` | 3.51953125000000e0 / 2.20218118049671e-1 / 1.21026050683022e-2 / 2.29167100730909e-1 / 2.28871873710187e-1 | — |
| Fixed | `denoiser_07` | 6.40625000000000e-1 / 9.80028828584142e-2 / 2.54081861005584e-3 / 1.14862281405848e-1 / 1.14170125615810e-1 | — |
| Fixed | `denoiser_08` | 2.4921875 / 0.2474644558111882 / 0.018554744803686463 / 0.3813843333595774 / 0.3761760737686924 | — |
| Fixed | `scheduler_00` | 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 | — |
| Fixed | `scheduler_04` | 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 | — |
| Fixed | `scheduler_07` | 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 | — |
| Fixed | `scheduler_08` | 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 | — |
| Fixed | `text_encoder` | 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 | — |
| Fixed | `vae_decode` | 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 | — |

**Z-Image, pitcher**

| Comparison | Stage | Observed tuple | Observed / diagnostic ceiling |
| --- | --- | --- | --- |
| Free | `denoiser_00` | 7.09375000000000e0 / 5.90930529221174e-1 / 5.76842705310885e-2 / 4.37122838684812e-1 / 4.34739394115076e-1 | 7.96424160772426e-01 / 7.96939351613181e-01 / 7.92475209933899e-01 / 7.95057909575868e-01 / 7.95643107824078e-01 |
| Free | `denoiser_01` | 6.78125 / 0.6983380596148417 / 0.10750550762747257 / 0.5494376954184419 / 0.5473176037360984 | — |
| Free | `denoiser_02` | 6.203125 / 0.6159483441949968 / 0.09809166269321601 / 0.5256619472689329 / 0.5228466021528967 | — |
| Free | `denoiser_03` | 6.3125 / 0.6114276253557692 / 0.09472841515456376 / 0.5206710633507136 / 0.5181108134796784 | — |
| Free | `denoiser_04` | 6.34375000000000e0 / 6.10659377424664e-1 / 9.67035145789155e-2 / 5.25753983818317e-1 / 5.23792061869495e-1 | 8.06887560417197e-01 / 7.91522200161587e-01 / 7.81758404033270e-01 / 7.89894807419346e-01 / 7.89556921720674e-01 |
| Free | `denoiser_05` | 5.953125 / 0.6117038315851677 / 0.09864537715696253 / 0.5302366315193262 / 0.5279109132990323 | — |
| Free | `denoiser_06` | 6.55078125 / 0.6227226822238321 / 0.10288063191434837 / 0.5369716208131528 / 0.5350419857304558 | — |
| Free | `denoiser_07` | 7.05468750000000e0 / 6.61986416341787e-1 / 1.16424522105790e-1 / 5.63130821945634e-1 / 5.63088398996323e-1 | 9.21338317879065e-01 / 7.92228837173034e-01 / 7.83475922650000e-01 / 7.94709034639619e-01 / 7.94873516369739e-01 |
| Free | `denoiser_08` | 6.390625 / 0.7817012531033903 / 0.18087915722037162 / 0.9416773100105931 / 0.9206052186431738 | — |
| Free | `final_image` | 0.93359375 / 0.14187895015671728 / 0.02321219989206802 / 0.2554326966371798 / 0.25440779932257856 | — |
| Free | `scheduler_00` | 3.22443306446075e-1 / 2.68604882420507e-2 / 4.00688237640501e-4 / 4.57645791157926e-2 / 4.55135955826776e-2 | 7.96352942568721e-01 / 7.96810686504026e-01 / 7.94071021879709e-01 / 7.94799915175280e-01 / 7.94858462848020e-01 |
| Free | `scheduler_01` | 0.6274148970842361 / 0.05559152395830748 / 0.0018821068305916455 / 0.09620436857032182 / 0.09561755084722925 | — |
| Free | `scheduler_02` | 0.9795929491519928 / 0.0903413198761278 / 0.005440985755089889 / 0.15658908507831326 / 0.15603611742427922 | — |
| Free | `scheduler_03` | 1.4678740501403809 / 0.13629716833165464 / 0.013519364162455583 / 0.23360988029463536 / 0.23349808182843876 | — |
| Free | `scheduler_04` | 2.04711508750916e0 / 1.96557398067559e-1 / 2.97224949984699e-2 / 3.29142014987612e-1 / 3.27223688879761e-1 | 8.19501636312714e-01 / 7.90657272999031e-01 / 7.81965140712178e-01 / 7.85916941231165e-01 / 7.86406365969144e-01 |
| Free | `scheduler_05` | 2.7971150875091553 / 0.27815271879107334 / 0.05746512480294941 / 0.4268330069511781 / 0.42659796930809646 | — |
| Free | `scheduler_06` | 3.896698772907257 / 0.39561159991725015 / 0.09193935743402204 / 0.5258507804310519 / 0.5239381279227182 | — |
| Free | `scheduler_07` | 5.87886595726013e0 / 5.80932365481270e-1 / 1.17353749764011e-1 / 5.89489577410656e-1 / 5.87869050489780e-1 | 8.42123758381339e-01 / 7.90706908236382e-01 / 7.80277591516031e-01 / 8.00828117661535e-01 / 7.98735122948071e-01 |
| Free | `scheduler_08` | 5.87886595726013e0 / 5.80932365481270e-1 / 1.17353749764011e-1 / 5.89489577410656e-1 / 5.87869050489780e-1 | 8.42123758381339e-01 / 7.90706908236382e-01 / 7.80277591516031e-01 / 8.00828117661535e-01 / 7.98735122948071e-01 |
| Free | `text_encoder` | 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 | exact / exact / exact / exact / exact |
| Free | `vae_decode` | 1.86718750000000e0 / 2.83760535679032e-1 / 1.28906210888469e-1 / 5.77286297056872e-1 / 5.75455476100498e-1 | 7.96581697952218e-01 / 7.91521717375264e-01 / 7.84101039467573e-01 / 7.91236701009967e-01 / 7.91330412679453e-01 |
| Fixed | `denoiser_00` | 7.37500000000000e0 / 5.49173463639840e-1 / 4.98866227489732e-2 / 4.10838343064063e-1 / 4.07898177104734e-1 | — |
| Fixed | `denoiser_04` | 2.63525390625000e0 / 1.65507853622407e-1 / 7.08584039155735e-3 / 1.68630898808096e-1 / 1.68337652218582e-1 | — |
| Fixed | `denoiser_07` | 1.12500000000000e0 / 9.00595149553465e-2 / 2.15324918710469e-3 / 1.02544468248766e-1 / 1.01664157193400e-1 | — |
| Fixed | `denoiser_08` | 1.92578125 / 0.1811669212401176 / 0.009788327126590834 / 0.2625213514530411 / 0.25844175867185465 | — |
| Fixed | `scheduler_00` | 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 | — |
| Fixed | `scheduler_04` | 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 | — |
| Fixed | `scheduler_07` | 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 | — |
| Fixed | `scheduler_08` | 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 | — |
| Fixed | `text_encoder` | 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 | — |
| Fixed | `vae_decode` | 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 | — |

</details>

### BF16 and 8-bit regression checks

The reference Mac ran every README opt-in command. Both independent
BF16 G3a suites passed and reproduced the 573-row G8b ledger byte for
byte (SHA-256 `483e315c081683dc1e684f7641bca4e13491628cc9a188c0aae8266765f3c93d`).
The 8-bit production replay passed all 510 schema 7 comparisons,
reproducing all 750 metric values and 12 paired image digests. Both BF16
256² serving digests matched G8b.

| Model | BF16 CLI PNG SHA-256 at 256² |
| --- | --- |
| Klein | `03355bb3d520294e141e9254b53c107001e435b8eb4d77feeedbd2e18fc49097` |
| Z-Image | `288d8b89411af7fbe2e81a3ded4ffda7ed6f5b00ee8360012c4fe05e15a6f3d5` |

The release public daemon suite for `ead823a` passed seven checks,
including explicit 4-bit generation and repeatability for both models,
suppression of discovery in default 4-bit epochs before image review,
precision mismatch rejection,
packed-weight admission and oversize refusal. The BF16 checks covered
both 2048² runs and observability. The pure tier passed formatting,
all-target Clippy with and without default features, and all 57
workspace tests. The store tests exercised both packed layouts,
idempotent conversion, mode mismatch, incorrect recipe, corrupt
payload and missing shard errors. Revision 1 schemas add the `u4`
value for explicit 4-bit requests and matching discovery and results.

After independent image review passed, `e059a23` removed the review
switch. Both release packed-mode daemon tests passed on the reference
Mac under the shared GPU lock. A standard 4-bit epoch advertised
`optimized` / `u4` and generated repeatable PNGs for both models. It
rejected reference and 8-bit requests and refused oversized jobs.

### Same-build daemon measurements

The Standard pair at `ead823a` ran six sequential daemon epochs at
512×512 through the public CLI. Each epoch ran one model-cold job and
five resident jobs. The cold wall time includes store verification and
weight loading. Warm time is the median of the five resident CLI runs.
Daemon footprint is the lifetime physical high-water mark over each
epoch. MLX peaks are allocator high-water counters for the cold job and
the largest resident job. All measured peaks remained below the
corresponding admission estimates. Each mode reproduced its own PNG
across the six jobs. BF16 and 8-bit PNG digests matched the respective
G8b cohorts.

| Workload | Mode | Cold (s) | Warm median (s) | Daemon peak bytes | MLX cold / warm peak bytes | Estimated peak bytes |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Klein, 4 steps | BF16 | 14.28 | 2.90 | 9808141152 | 16464968982 / 16464968982 | 18181654982 |
| Klein, 4 steps | 8-bit | 13.88 | 3.11 | 6362943832 | 13014498582 / 13014498582 | 14731211974 |
| Klein, 4 steps | 4-bit | 12.40 | 2.91 | 4510321760 | 11174247702 / 11174247702 | 12890960966 |
| Z-Image, 9 steps | BF16 | 26.03 | 7.00 | 22213590304 | 22628068758 / 22628068758 | 25423695302 |
| Z-Image, 9 steps | 8-bit | 24.56 | 7.68 | 16466160824 | 16874335638 / 16874335638 | 19665591942 |
| Z-Image, 9 steps | 4-bit | 23.02 | 7.25 | 13387850824 | 13803318678 / 13803318678 | 16594574214 |

Relative to BF16, 4-bit reduced peak daemon footprint by 54.0% for
Klein and 39.7% for Z-Image. Peak MLX memory fell by 32.1% and 39.0%.
Model-cold time fell by 13.2% and 11.6%. Klein's warm difference was
+0.3%, within the established 2% noise floor. Z-Image's warm time
increased 3.6%. Both 4-bit workloads were faster warm than the 8-bit
controls in these sequential cohorts.

With the default reference Mac budget and an empty epoch, the largest
admissible square increased from 1888 to 1984 to 2016 for Klein and
from 1680 to 1856 to 1936 for Z-Image across BF16, 8-bit and 4-bit.
The static maximum remains 2048. These are sequential measurements on
one reference host. The reviewer’s BF16 and 8-bit Benchmark
no-regression runs comparing main with `ead823a` were within budget.
The reviewer owns the detailed Benchmark record. The clean Standard
pairs used for the initial review are under
`build/g8c-baseline-bin/` and `build/g8c-candidate-bin/`.
[Reviewer instructions](https://github.com/brampf/resut-engine/blob/37bb8bac6bd4007fb0dffc2b08e735ec8d663697/README.md#4-bit-conversion-and-reviewer-runs).

## G8b — Production 8-bit quantization

The user approved “Amend exceeded bars” on 2026-12-14. Commit
`69fb176` records schema 7 and amends only the 57 exceeded 8-bit
ceilings. The test checks the amendment against the archived
measurements and verifies the unchanged entries against R3. Comparing
the BF16 portions of schemas 6 and 7 confirmed byte equality apart
from the schema version and added decision comment. These ceilings are
regression guards for the Engine's packed representation.

The candidate uses one verified conversion per model revision per
store root. The CLI writes the packed representation in a separate
store and the daemon exposes the explicit installed profile. The
admission plan charges the installed shards' exact logical bytes.
[Conversion, serving and verification details](../adr/0019-8-bit-qualification.md).

| Model | BF16 converted bytes | 8-bit converted bytes | BF16 total store bytes | 8-bit total store bytes |
| --- | ---: | ---: | ---: | ---: |
| Klein | 14,078,577,094 | 10,628,134,086 | 30,058,708,839 | 26,608,265,831 |
| Z-Image | 20,252,118,470 | 14,494,015,110 | 53,100,424,003 | 47,342,320,643 |

Store sizes sum verified assets and exclude manifest and directory
overhead. APFS clones can share original blocks. The converted payload
saving was 24.5% for Klein and 28.4% for Z-Image.

### Numerical and serving checks

The reference M5 Pro ran the GPU suite under `lockf -k "$RESUT_GPU_LOCK"`.
Both independent BF16 G3a tests passed. Their 573 ledger rows
matched the previous replay byte for byte
(SHA-256 `483e315c081683dc1e684f7641bca4e13491628cc9a188c0aae8266765f3c93d`).

The release paired model suite passed all 510 schema 7 comparisons
across the six fixtures, using the production loader and fully verified
store. All 750 observed metric values were identical to the investigation
probe. The R3 step 1 test decoded and checked all 12 RGB8 images against
their normalized tensors. All 12 image hashes matched the previously
reviewed pairs. All pairs passed R3 steps 2 and 3 in blind review.
Both Z-Image pitcher images showed soft window light.
The local production image bytes and per-stage ledger are in ignored
`build/g8b-production-images/` and `build/g8b-production/gpu-q8-models.log`.

The release public daemon suite passed all six tests, including
reference PNG regression, both opt-in 2048² BF16 loads, 8-bit generation
and repeatability for both models, precision mismatch rejection and
admission refusal. The BF16 serving PNG SHA-256 digests at 256² matched
the prior release tests.

| Model | BF16 CLI PNG SHA-256 at 256² |
| --- | --- |
| Klein | `03355bb3d520294e141e9254b53c107001e435b8eb4d77feeedbd2e18fc49097` |
| Z-Image | `288d8b89411af7fbe2e81a3ded4ffda7ed6f5b00ee8360012c4fe05e15a6f3d5` |

With the default reference Mac budget and an empty daemon epoch,
capabilities reported a largest admissible square of 1888 → 1984
for Klein and 1680 → 1856 for Z-Image when switching from BF16 to
8-bit. The static model maximum remains 2048. The 8-bit CLI test also
generated both models under an explicit 20 GiB budget and refused
oversize jobs before admission.

### Same-build daemon measurements

The clean Standard binary pair from `fb8b7cd` ran both modes at
512×512 through the public CLI and daemon. Four fresh daemon epochs
each ran one model-cold job and five resident jobs. The cold wall
time includes store verification and weight loading. Warm time is the
median of the five resident CLI runs. The daemon footprint is Darwin's
lifetime high-water mark over each epoch. MLX peaks are allocator
high-water counters, reported here for the cold job and the largest
resident job. The admission column gives the estimate for the workload.
Each mode reproduced its own PNG across all six trials. Both BF16
512² digests also matched the retained G8a serving results.

| Workload | Mode | Cold (s) | Warm median (s) | Daemon peak bytes | MLX cold / warm peak bytes | Estimated peak bytes |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Klein, 4 steps | BF16 | 14.76 | 2.88 | 9815284648 | 16464968982 / 16464968982 | 18181654982 |
| Klein, 4 steps | 8-bit | 13.45 | 3.17 | 6353850808 | 13014498582 / 13014498582 | 14731211974 |
| Z-Image, 9 steps | BF16 | 25.68 | 6.83 | 22202334496 | 22628068758 / 22628068758 | 25423695302 |
| Z-Image, 9 steps | 8-bit | 24.46 | 7.46 | 16453102848 | 16874335638 / 16874335638 | 19665591942 |

Both 8-bit profiles met the lower-store-size and lower-daemon-footprint
targets. Klein's footprint fell by 35.3% and its MLX peak by 21.0%.
Z-Image's footprint fell by 25.9% and its MLX peak by 25.4%. Cold
time fell by 8.9% and 4.8% respectively. Warm median time rose by
10.1% for Klein and 9.2% for Z-Image, beyond the declared 2% noise
floor. Each measured peak was below its admission estimate.

These are sequential Engine measurements on the reference Mac.
The independent reviewer owns the formal Benchmark ABBA comparison
against main and the comparison against the MFLUX 8-bit mode. The clean
Standard pairs for baseline `cdf3a94` and candidate `fb8b7cd` are
under `build/g8b-baseline-bin/` and `build/g8b-candidate-bin/`.
[Client selection and build commands](https://github.com/brampf/resut-engine/blob/37bb8bac6bd4007fb0dffc2b08e735ec8d663697/README.md#8-bit-conversion-and-generation).

### Verification tiers

- Pure tier passed formatting, both all-target Clippy variants and
  all 56 workspace tests. Store tests checked the packed tensor layout,
  conversion retry and mismatched, corrupt and missing quantized data.
  Published contract schemas were byte-identical.
- Reference Mac GPU tier passed every README opt-in command, including
  synthetic Metal and affine probes, both BF16 G3a suites, both release
  8-bit comparisons, the Z-Image library and TF32-disabled FP32 witness
  checks, and all six release daemon checks.
- Validation covers the pinned checkpoints and three reference prompts
  per model. The daemon advertises the installed precision for each
  model and uses the configured store for its serving epoch. Paired
  Benchmark speed and footprint verdicts remain pending independent review.

## G8b — 8-bit qualification stopped

The user froze the R3 8-bit ceilings on 2026-12-14. Commit
`0dd7339` records all 78 ceiling and diagnostic entries in schema 6.
The pure transcription test and the reviewer confirmed the exact decimal
spellings and the unchanged BF16 values. The reviewer confirmed the
original stop at Klein boat and reported that both the Klein pear and
boat image pairs were practically indistinguishable in a blind review.
All four images passed R3 steps 2 and 3.

On 2026-12-14 the user approved a bounded investigation. The original
and extended probes ran on the reference M5 Pro, 64 GiB, macOS 27.2.1,
with Rust 1.99.1 and the Engine's pinned MLX 0.32.2 via mlx-rs 0.34.0.
All Metal and model commands used `lockf -k "$RESUT_GPU_LOCK"`.
The [original probe](https://github.com/brampf/resut-engine/blob/swift-migration-evidence/drafts/g8b/README.md) is in Git. The
investigation diff, commands and raw receipts are under ignored
`build/g8b-investigation/`.

### Full paired matrix

Both independent BF16 G3a suites from the original run passed. Their
573 ledger rows, including 555 gated values, matched the G7c ledger
byte for byte. The extended probe used the same BF16 and 8-bit
execution paths and paired each case with the same prompt, geometry,
schedule and verified noise. The fixed comparisons fed both modes the
same recorded G3a BF16 stage inputs. The packed selection matched the
R3 totals for both models, 100 matrices and 3,680,501,760 weights for
Klein, and 270 matrices and 6,142,033,920 weights for Z-Image.

The complete matrix has 750 observations, including 510 gating
comparisons. It contains 57 exceedances across four fixtures, 53
free-running and four fixed-input. Text was exact in both comparisons.
Fixed scheduler and VAE outputs were exact. Z-Image's last Euler update
preserved the input bit for bit in both modes. Stage 08 denoiser output,
final normalized RGB and extra solver steps were recorded as diagnostics
where schema 6 supplies no ceiling.

| Model | Fixture | Free exceedances | Fixed exceedances | Largest observed / ceiling |
| --- | --- | ---: | ---: | --- |
| Klein | pear | 0 | 0 | Pass |
| Klein | boat | 28 | 0 | 3.3265×, free `denoiser_02` cosine distance |
| Klein | pitcher | 21 | 3 | 1.8980×, free `vae_decode` cosine distance |
| Z-Image | pear | 4 | 0 | 1.4202×, free `scheduler_00` maximum absolute error |
| Z-Image | boat | 0 | 0 | Pass |
| Z-Image | pitcher | 0 | 1 | 1.3098×, fixed `denoiser_04` maximum absolute error |

### Free-running propagation

Each sequence is maximum channel-relative L₂ at every step in order.
The effective denoiser error grew by 2.70×, 5.02× and 3.38× for
Klein pear, boat and pitcher, respectively. It grew by 5.19×, 7.09×
and 6.84× for Z-Image pear, boat and pitcher through step 07. The last
Z-Image evaluation is shown in parentheses because its update has zero
weight.

| Model | Fixture | Denoiser | Scheduler |
| --- | --- | --- | --- |
| Klein | pear | 0.01925 → 0.04780 → 0.05095 → 0.05194 | 0.00282 → 0.00714 → 0.02079 → 0.06066 |
| Klein | boat | 0.02577 → 0.05476 → 0.09669 → 0.12946 | 0.00256 → 0.00608 → 0.02442 → 0.13192 |
| Klein | pitcher | 0.07925 → 0.18837 → 0.24141 → 0.26769 | 0.00401 → 0.01369 → 0.05628 → 0.30344 |
| Z-Image | pear | 0.05886 → 0.14181 → 0.18358 → 0.20790 → 0.20710 → 0.21567 → 0.24134 → 0.30548 (0.83033) | 0.00677 → 0.02241 → 0.04393 → 0.06664 → 0.09243 → 0.12297 → 0.19423 → 0.33651 → 0.33651 |
| Z-Image | boat | 0.03882 → 0.07399 → 0.11593 → 0.12530 → 0.14486 → 0.18439 → 0.20598 → 0.27529 (0.67474) | 0.00354 → 0.00631 → 0.01242 → 0.02357 → 0.04425 → 0.08008 → 0.14852 → 0.26128 → 0.26128 |
| Z-Image | pitcher | 0.03126 → 0.10137 → 0.13544 → 0.13728 → 0.14378 → 0.15259 → 0.16246 → 0.21369 (0.49402) | 0.00324 → 0.00792 → 0.01697 → 0.03079 → 0.05101 → 0.08585 → 0.13793 → 0.18859 → 0.18859 |

For Klein boat, fixed-input denoiser step 02 reached 0.02788 by the
same measure, versus 0.09669 free-running. At step 03 it reached
0.03013 fixed and 0.12946 free. The divergence grows when each mode
feeds its own earlier scheduler state forward.

### Klein boat first-step localization

The Engine BF16 and 8-bit runs had identical initial latent and text
conditioning, timestep and positions. The first-step comparison reproduced
the three free-running exceedances: cosine distance 9.50265e-5
versus 7.882e-5, maximum channel-relative L₂ 0.0257745 versus
0.02412 and p99 0.0256523 versus 0.02289.

With the latent, time, positions and denoiser held fixed, the recorded G3a
caption in place of the Engine caption lowered the paired maximum
channel-relative L₂ from 0.0257745 to 0.0226528 and p99 from 0.0256523
to 0.0224358. Both fell under the free-running ceilings. Cosine distance
rose from 9.50265e-5 to 1.20298e-4. The BF16 output's maximum
channel-relative L₂ versus the archived G3a output fell from
0.0490243 to 0.0108804 with that caption substitution. The Engine
caption itself differed from G3a by 0.175976 maximum channel-relative
L₂. The intervention shows that conditioning changes both the BF16
response and its sensitivity to quantization.

The representation passed two independent checks. The host audit decoded
little-endian U32 lanes with `s·q + β` over 1,658,880 sampled weights,
using the first, middle and last output rows of every matrix. Weight
RMSE against BF16 was 0.000181983, versus 0.0354040 with reversed lanes.
Across 900 dot products on captured BF16 activations, FP64 dots on
BF16-rounded reconstructed weights matched all 900 native BF16 results
after final rounding. Dots on the unrounded affine weights differed
from native outputs by 0.00666853 RMSE, and dots on the original BF16
weights differed by 0.0217263 RMSE. These samples characterize the
observed rounding and accumulation behavior for the tested inputs.

For the version check, the public MLX 0.32.5 binary repacked the same
source matrices on Metal. All 920,125,440 packed U32 words and
57,507,840 values in each BF16 metadata array matched MLX 0.32.2
bit for bit. Using the Engine's captured activations and packed
matrices, all 651,755,520 BF16 output words matched on the 100 linears
in boat's first denoiser evaluation. The evaluation output also matched
the unaudited run. [MLX binary](https://pypi.org/project/mlx/0.32.5/),
[Metal binary](https://pypi.org/project/mlx-metal/0.32.5/).

This rules out conversion bytes and a packed-kernel version difference
as explanations on the captured first-step activations. It supports
conditioning and other BF16 stack differences as the source of the
different sensitivity. The R3 summary reports drift between its BF16
stack and G3a, but the permitted handoff does not include the R3 BF16
caption or the R3 layer input tensors. The G3a caption swap explains
the direction of two channel metrics and leaves the cosine excess.
The exact R3 caption effect and the remaining stack contribution
therefore remain unresolved. The probe found no deviation from the
specified 8-bit profile.

### Reproducibility and blind review

Klein boat and pitcher each ran twice in new processes that reloaded
the BF16 models and regenerated the packed weights. For each fixture,
both runs agreed on all 19 stage tensor digests per mode, the metrics
and exceedances, and both PNG digests. The metrics and PNG digests
also matched the full matrix. The tensor receipts fingerprint the
contiguous FP32 widenings of the finite BF16 values and preserve their
bit patterns, including signed zeros.

All 12 images passed the R3 step 1 RGB8 decode and dimension tests.
Decoded samples matched the rounding of the finite, normalized,
nonconstant tensors. The local blind index (local `build/g8b-blind-review/index.json`)
holds the randomized filenames, full SHA-256 digests, prompts and
dimensions for all six pairs. The mode key is separate at
`build/g8b-checks/image-key.json`. The eight added images await
independent visual review.

At the investigation stop, 8-bit stayed unavailable and schema 6
was still frozen. No persistent quantized conversion or performance
comparison was part of this investigation.

### Complete exceedances and measurements

| Model | Fixture | Comparison | Stage | Metric | Observed | Frozen ceiling | Observed / ceiling |
| --- | --- | --- | --- | --- | ---: | ---: | ---: |
| Klein | boat | Free | denoiser_00 | cosine_distance | 9.50265284284102e-5 | 7.88200000000000e-5 | 1.2056× |
| Klein | boat | Free | denoiser_00 | max_channel_relative_l2 | 2.57744884994813e-2 | 2.41200000000000e-2 | 1.0686× |
| Klein | boat | Free | denoiser_00 | p99_channel_relative_l2 | 2.56523472512257e-2 | 2.28900000000000e-2 | 1.1207× |
| Klein | boat | Free | denoiser_02 | max_absolute | 1.06640625000000e0 | 3.77900000000000e-1 | 2.8219× |
| Klein | boat | Free | denoiser_02 | rmse | 6.17902358545788e-2 | 3.79800000000000e-2 | 1.6269× |
| Klein | boat | Free | denoiser_02 | cosine_distance | 1.47695361212163e-3 | 4.44000000000000e-4 | 3.3265× |
| Klein | boat | Free | denoiser_02 | max_channel_relative_l2 | 9.66942419210514e-2 | 4.83400000000000e-2 | 2.0003× |
| Klein | boat | Free | denoiser_02 | p99_channel_relative_l2 | 8.49967391345691e-2 | 4.67300000000000e-2 | 1.8189× |
| Klein | boat | Free | denoiser_03 | max_absolute | 9.29687500000000e-1 | 9.13100000000000e-1 | 1.0182× |
| Klein | boat | Free | denoiser_03 | rmse | 8.02049008567529e-2 | 5.65600000000000e-2 | 1.4180× |
| Klein | boat | Free | denoiser_03 | cosine_distance | 2.39265859291993e-3 | 9.48500000000000e-4 | 2.5226× |
| Klein | boat | Free | denoiser_03 | max_channel_relative_l2 | 1.29464152517424e-1 | 8.92100000000000e-2 | 1.4512× |
| Klein | boat | Free | denoiser_03 | p99_channel_relative_l2 | 1.16768580861793e-1 | 8.40000000000000e-2 | 1.3901× |
| Klein | boat | Free | scheduler_02 | max_absolute | 1.91406250000000e-1 | 7.32500000000000e-2 | 2.6131× |
| Klein | boat | Free | scheduler_02 | rmse | 1.25392837638977e-2 | 8.30700000000000e-3 | 1.5095× |
| Klein | boat | Free | scheduler_02 | cosine_distance | 1.22001718671827e-4 | 4.28300000000000e-5 | 2.8485× |
| Klein | boat | Free | scheduler_02 | max_channel_relative_l2 | 2.44202811855398e-2 | 1.37400000000000e-2 | 1.7773× |
| Klein | boat | Free | scheduler_02 | p99_channel_relative_l2 | 2.39435285909429e-2 | 1.34000000000000e-2 | 1.7868× |
| Klein | boat | Free | scheduler_03 | max_absolute | 7.92968750000000e-1 | 7.22700000000000e-1 | 1.0972× |
| Klein | boat | Free | scheduler_03 | rmse | 6.46319435965250e-2 | 4.40000000000000e-2 | 1.4689× |
| Klein | boat | Free | scheduler_03 | cosine_distance | 2.57334887831162e-3 | 9.53600000000000e-4 | 2.6986× |
| Klein | boat | Free | scheduler_03 | max_channel_relative_l2 | 1.31919011061862e-1 | 8.33600000000000e-2 | 1.5825× |
| Klein | boat | Free | scheduler_03 | p99_channel_relative_l2 | 1.21722621254728e-1 | 7.82600000000000e-2 | 1.5554× |
| Klein | boat | Free | vae_decode | max_absolute | 4.04296875000000e-1 | 3.03400000000000e-1 | 1.3326× |
| Klein | boat | Free | vae_decode | rmse | 1.41167499344470e-2 | 1.05600000000000e-2 | 1.3368× |
| Klein | boat | Free | vae_decode | cosine_distance | 4.80031291011485e-4 | 2.21500000000000e-4 | 2.1672× |
| Klein | boat | Free | vae_decode | max_channel_relative_l2 | 3.65195194494590e-2 | 2.73000000000000e-2 | 1.3377× |
| Klein | boat | Free | vae_decode | p99_channel_relative_l2 | 3.64103476875429e-2 | 2.72100000000000e-2 | 1.3381× |
| Klein | pitcher | Free | denoiser_02 | max_absolute | 4.71093750000000e0 | 3.81900000000000e0 | 1.2336× |
| Klein | pitcher | Free | denoiser_02 | rmse | 2.06596240971854e-1 | 2.02600000000000e-1 | 1.0197× |
| Klein | pitcher | Free | denoiser_02 | cosine_distance | 1.69607879583819e-2 | 1.30500000000000e-2 | 1.2997× |
| Klein | pitcher | Free | denoiser_03 | rmse | 2.43570297215023e-1 | 2.32900000000000e-1 | 1.0458× |
| Klein | pitcher | Free | denoiser_03 | cosine_distance | 2.24318897160555e-2 | 1.64100000000000e-2 | 1.3670× |
| Klein | pitcher | Free | denoiser_03 | max_channel_relative_l2 | 2.67691162006324e-1 | 2.66900000000000e-1 | 1.0030× |
| Klein | pitcher | Free | denoiser_03 | p99_channel_relative_l2 | 2.63396078336411e-1 | 2.58100000000000e-1 | 1.0205× |
| Klein | pitcher | Free | scheduler_02 | max_absolute | 7.81250000000000e-1 | 6.91000000000000e-1 | 1.1306× |
| Klein | pitcher | Free | scheduler_02 | rmse | 3.39661913090236e-2 | 3.26700000000000e-2 | 1.0397× |
| Klein | pitcher | Free | scheduler_02 | cosine_distance | 7.88761175898989e-4 | 5.83600000000000e-4 | 1.3515× |
| Klein | pitcher | Free | scheduler_02 | max_channel_relative_l2 | 5.62819392978531e-2 | 5.21400000000000e-2 | 1.0794× |
| Klein | pitcher | Free | scheduler_02 | p99_channel_relative_l2 | 5.54401062284342e-2 | 5.11100000000000e-2 | 1.0847× |
| Klein | pitcher | Free | scheduler_03 | max_absolute | 4.26562500000000e0 | 4.18300000000000e0 | 1.0198× |
| Klein | pitcher | Free | scheduler_03 | rmse | 2.11927210187579e-1 | 1.99900000000000e-1 | 1.0602× |
| Klein | pitcher | Free | scheduler_03 | cosine_distance | 2.35045682995115e-2 | 1.66400000000000e-2 | 1.4125× |
| Klein | pitcher | Free | scheduler_03 | max_channel_relative_l2 | 3.03443048264974e-1 | 2.60300000000000e-1 | 1.1657× |
| Klein | pitcher | Free | scheduler_03 | p99_channel_relative_l2 | 2.96497985149755e-1 | 2.57700000000000e-1 | 1.1506× |
| Klein | pitcher | Free | vae_decode | rmse | 6.96217651488829e-2 | 5.69000000000000e-2 | 1.2236× |
| Klein | pitcher | Free | vae_decode | cosine_distance | 5.85161576413185e-3 | 3.08300000000000e-3 | 1.8980× |
| Klein | pitcher | Free | vae_decode | max_channel_relative_l2 | 1.21926724105202e-1 | 8.89700000000000e-2 | 1.3704× |
| Klein | pitcher | Free | vae_decode | p99_channel_relative_l2 | 1.21624169607036e-1 | 8.89500000000000e-2 | 1.3673× |
| Klein | pitcher | Fixed | denoiser_00 | cosine_distance | 2.37795293777254e-3 | 1.91700000000000e-3 | 1.2405× |
| Klein | pitcher | Fixed | denoiser_00 | max_channel_relative_l2 | 1.09487320882890e-1 | 9.99200000000000e-2 | 1.0957× |
| Klein | pitcher | Fixed | denoiser_00 | p99_channel_relative_l2 | 1.06025750856450e-1 | 9.93500000000000e-2 | 1.0672× |
| Z-Image | pear | Free | denoiser_00 | max_absolute | 9.72656250000000e-1 | 6.84900000000000e-1 | 1.4201× |
| Z-Image | pear | Free | denoiser_00 | cosine_distance | 8.83914722013213e-4 | 8.80700000000000e-4 | 1.0037× |
| Z-Image | pear | Free | scheduler_00 | max_absolute | 4.42116856575012e-2 | 3.11300000000000e-2 | 1.4202× |
| Z-Image | pear | Free | scheduler_00 | cosine_distance | 6.46445534668860e-6 | 6.43600000000000e-6 | 1.0044× |
| Z-Image | pitcher | Fixed | denoiser_04 | max_absolute | 1.30468750000000e0 | 9.96100000000000e-1 | 1.3098× |

<details>
<summary>All 750 observed metric values</summary>

Tuple order is maximum absolute error, RMSE, cosine distance, maximum
channel-relative L₂ and p99 channel-relative L₂. The schema 6 file
contains the frozen ceilings. Diagnostic rows include unsampled solver
steps, Z-Image denoiser step 8 and final normalized RGB.

**Klein, pear**

| Comparison | Stage | Observed tuple |
| --- | --- | --- |
| Free | denoiser_00 | 2.03125000000000e-1 / 1.97539822590426e-2 / 8.27695609246781e-5 / 1.92510913534347e-2 / 1.81752315187252e-2 |
| Free (diagnostic) | denoiser_01 | 0.39788818359375 / 0.03586941213733771 / 0.0004987483708663865 / 0.04780379051132987 / 0.04231024800765203 |
| Free | denoiser_02 | 5.03906250000000e-1 / 4.17218165186220e-2 / 6.08285404117059e-4 / 5.09471856261176e-2 / 4.88346146751881e-2 |
| Free | denoiser_03 | 6.48437500000000e-1 / 4.36571552100135e-2 / 6.65954771172816e-4 / 5.19381442042728e-2 / 5.08349919337583e-2 |
| Free (diagnostic) | final_image | 0.40380859375 / 0.011579441953553194 / 0.00012138761584734592 / 0.01927208576419741 / 0.01917274144668714 |
| Free | scheduler_00 | 1.56250000000000e-2 / 1.64157043183972e-3 / 1.48437948466196e-6 / 2.82222797370654e-3 / 2.48561446838533e-3 |
| Free (diagnostic) | scheduler_01 | 0.033203125 / 0.0038038175725136655 / 8.991371561406503e-6 / 0.007138516365691019 / 0.006046640214174892 |
| Free | scheduler_02 | 1.06445312500000e-1 / 9.36010464815863e-3 / 6.99367141269169e-5 / 2.07890855707844e-2 / 1.80887505767162e-2 |
| Free | scheduler_03 | 5.35156250000000e-1 / 3.71339452441866e-2 / 8.09874438080893e-4 / 6.06562264085717e-2 / 5.93754011035177e-2 |
| Free | text_encoder | 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 |
| Free | vae_decode | 8.07617187500000e-1 / 2.31673810093207e-2 / 7.85486603141372e-4 / 4.42849497571052e-2 / 4.41465415698261e-2 |
| Fixed | denoiser_00 | 2.03125000000000e-1 / 1.91408177058092e-2 / 7.73830956088961e-5 / 1.76590827281773e-2 / 1.67854850629888e-2 |
| Fixed | denoiser_02 | 1.64062500000000e-1 / 1.64473678528734e-2 / 9.45318620115820e-5 / 1.95813558065206e-2 / 1.78259041648706e-2 |
| Fixed | denoiser_03 | 4.76562500000000e-1 / 1.83652665600760e-2 / 1.18241725363455e-4 / 3.17595297278476e-2 / 2.62607743024448e-2 |
| Fixed | scheduler_00 | 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 |
| Fixed | scheduler_02 | 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 |
| Fixed | scheduler_03 | 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 |
| Fixed | text_encoder | 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 |
| Fixed | vae_decode | 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 |

**Klein, boat**

| Comparison | Stage | Observed tuple |
| --- | --- | --- |
| Free | denoiser_00 | 1.32812500000000e-1 / 1.88997954319041e-2 / 9.50265284284102e-5 / 2.57744884994813e-2 / 2.56523472512257e-2 |
| Free (diagnostic) | denoiser_01 | 0.42578125 / 0.038493503222051535 / 0.0006376647133778945 / 0.05476366823773555 / 0.05302574387852947 |
| Free | denoiser_02 | 1.06640625000000e0 / 6.17902358545788e-2 / 1.47695361212163e-3 / 9.66942419210514e-2 / 8.49967391345691e-2 |
| Free | denoiser_03 | 9.29687500000000e-1 / 8.02049008567529e-2 / 2.39265859291993e-3 / 1.29464152517424e-1 / 1.16768580861793e-1 |
| Free (diagnostic) | final_image | 0.2021484375 / 0.007051096605637526 / 6.9894332782372e-5 / 0.012227243448403318 / 0.012218542825138278 |
| Free | scheduler_00 | 1.56250000000000e-2 / 1.63692946867411e-3 / 1.44053141470923e-6 / 2.56028640224052e-3 / 2.35397787260406e-3 |
| Free (diagnostic) | scheduler_01 | 0.03125 / 0.004045368461804018 / 9.913647357140398e-6 / 0.0060841176991937185 / 0.005934511413476964 |
| Free | scheduler_02 | 1.91406250000000e-1 / 1.25392837638977e-2 / 1.22001718671827e-4 / 2.44202811855398e-2 / 2.39435285909429e-2 |
| Free | scheduler_03 | 7.92968750000000e-1 / 6.46319435965250e-2 / 2.57334887831162e-3 / 1.31919011061862e-1 / 1.21722621254728e-1 |
| Free | text_encoder | 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 |
| Free | vae_decode | 4.04296875000000e-1 / 1.41167499344470e-2 / 4.80031291011485e-4 / 3.65195194494590e-2 / 3.64103476875429e-2 |
| Fixed | denoiser_00 | 2.13867187500000e-1 / 2.12076736556392e-2 / 1.20297954610882e-4 / 2.26527540294150e-2 / 2.24358252592054e-2 |
| Fixed | denoiser_02 | 2.18750000000000e-1 / 1.79477382719882e-2 / 1.24677309728760e-4 / 2.78762507912685e-2 / 2.67997915873568e-2 |
| Fixed | denoiser_03 | 2.00683593750000e-1 / 1.78606699377938e-2 / 1.18779809722747e-4 / 3.01285769503723e-2 / 2.85786303586647e-2 |
| Fixed | scheduler_00 | 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 |
| Fixed | scheduler_02 | 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 |
| Fixed | scheduler_03 | 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 |
| Fixed | text_encoder | 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 |
| Fixed | vae_decode | 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 |

**Klein, pitcher**

| Comparison | Stage | Observed tuple |
| --- | --- | --- |
| Free | denoiser_00 | 8.20312500000000e-1 / 6.03630806401521e-2 / 1.51227334039383e-3 / 7.92488156363681e-2 / 7.69673933670700e-2 |
| Free (diagnostic) | denoiser_01 | 3.1640625 / 0.14133321455312553 / 0.009047596686371007 / 0.18837351017251072 / 0.17968953380635963 |
| Free | denoiser_02 | 4.71093750000000e0 / 2.06596240971854e-1 / 1.69607879583819e-2 / 2.41406558095632e-1 / 2.35088608074985e-1 |
| Free | denoiser_03 | 4.99121093750000e0 / 2.43570297215023e-1 / 2.24318897160555e-2 / 2.67691162006324e-1 / 2.63396078336411e-1 |
| Free (diagnostic) | final_image | 0.73828125 / 0.03481074817825753 / 0.0014500293428759692 / 0.06651186285927373 / 0.06620620139127315 |
| Free | scheduler_00 | 3.12500000000000e-2 / 2.51201272987735e-3 / 3.33811372366100e-6 / 4.00722092099083e-3 / 3.75656388756599e-3 |
| Free (diagnostic) | scheduler_01 | 0.1953125 / 0.009012420617892057 / 4.657686703291031e-5 / 0.013692147072494642 / 0.013300065769166801 |
| Free | scheduler_02 | 7.81250000000000e-1 / 3.39661913090236e-2 / 7.88761175898989e-4 / 5.62819392978531e-2 / 5.54401062284342e-2 |
| Free | scheduler_03 | 4.26562500000000e0 / 2.11927210187579e-1 / 2.35045682995115e-2 / 3.03443048264974e-1 / 2.96497985149755e-1 |
| Free | text_encoder | 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 |
| Free | vae_decode | 1.47656250000000e0 / 6.96217651488829e-2 / 5.85161576413185e-3 / 1.21926724105202e-1 / 1.21624169607036e-1 |
| Fixed | denoiser_00 | 9.84375000000000e-1 / 7.52366787287497e-2 / 2.37795293777254e-3 / 1.09487320882890e-1 / 1.06025750856450e-1 |
| Fixed | denoiser_02 | 7.14843750000000e-1 / 2.92173894371370e-2 / 3.38684327076955e-4 / 3.56577473545942e-2 / 3.47523648647483e-2 |
| Fixed | denoiser_03 | 3.68164062500000e-1 / 2.01580095342339e-2 / 1.53918272416620e-4 / 2.80728742625451e-2 / 2.65927254535745e-2 |
| Fixed | scheduler_00 | 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 |
| Fixed | scheduler_02 | 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 |
| Fixed | scheduler_03 | 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 |
| Fixed | text_encoder | 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 |
| Fixed | vae_decode | 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 |

**Z-Image, pear**

| Comparison | Stage | Observed tuple |
| --- | --- | --- |
| Free | denoiser_00 | 9.72656250000000e-1 / 7.54271806669942e-2 / 8.83914722013213e-4 / 5.88578711088548e-2 / 5.86592528338171e-2 |
| Free (diagnostic) | denoiser_01 | 1.9921875 / 0.18331903598790092 / 0.006407409462949709 / 0.14181040596488528 / 0.14060225482363517 |
| Free (diagnostic) | denoiser_02 | 2.359375 / 0.21868779096113666 / 0.010543829021566586 / 0.1835787611276 / 0.1820563365457759 |
| Free (diagnostic) | denoiser_03 | 2.546875 / 0.2207475954295226 / 0.010762786685973857 / 0.2078985149471106 / 0.20787985377015872 |
| Free | denoiser_04 | 2.35937500000000e0 / 2.12037484548380e-1 / 1.03135463912616e-2 / 2.07101372826292e-1 / 2.06825068225989e-1 |
| Free (diagnostic) | denoiser_05 | 2.4375 / 0.2228081950536573 / 0.011381370448459993 / 0.21567460284375342 / 0.21517685335120978 |
| Free (diagnostic) | denoiser_06 | 2.5546875 / 0.2397087002863426 / 0.013517320653772869 / 0.24133965839976407 / 0.24132473932303386 |
| Free | denoiser_07 | 3.58203125000000e0 / 2.94231915495939e-1 / 2.03967446403167e-2 / 3.05476249178716e-1 / 3.04054213728674e-1 |
| Free (diagnostic) | denoiser_08 | 4.46875 / 0.6091447715725394 / 0.09610294349887172 / 0.830334292700139 / 0.8148417257489926 |
| Free (diagnostic) | final_image | 0.671875 / 0.04429092417349887 / 0.0015803243620461371 / 0.07097505423723485 / 0.0705553137589602 |
| Free | scheduler_00 | 4.42116856575012e-2 / 3.42850982625504e-3 / 6.46445534668860e-6 / 6.76588395764345e-3 / 6.69789148316076e-3 |
| Free (diagnostic) | scheduler_01 | 0.11292615532875061 / 0.01182871633681317 / 8.479088295154646e-5 / 0.022407032569193214 / 0.022258187181640063 |
| Free (diagnostic) | scheduler_02 | 0.1819366216659546 / 0.02345452456262556 / 0.0003663700335790887 / 0.04393264554212871 / 0.04372591241457287 |
| Free (diagnostic) | scheduler_03 | 0.39112213253974915 / 0.03805316287337556 / 0.0010542205161120366 / 0.06664258731733637 / 0.06647861501834748 |
| Free | scheduler_04 | 6.43912345170975e-1 / 5.72664753237772e-2 / 2.51355323924418e-3 / 9.24251127679707e-2 / 9.22235263782022e-2 |
| Free (diagnostic) | scheduler_05 | 0.9921265840530396 / 0.0842740884728703 / 0.00514574706651616 / 0.12297244488752579 / 0.12232624476024363 |
| Free (diagnostic) | scheduler_06 | 1.5030640661716461 / 0.12539497387879164 / 0.008682341910634994 / 0.19422896200092715 / 0.19180719464952062 |
| Free | scheduler_07 | 2.57767343521118e0 / 2.00355959796694e-1 / 1.27178834243052e-2 / 3.36514715185227e-1 / 3.27622791204460e-1 |
| Free | scheduler_08 | 2.57767343521118e0 / 2.00355959796694e-1 / 1.27178834243052e-2 / 3.36514715185227e-1 / 3.27622791204460e-1 |
| Free | text_encoder | 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 |
| Free | vae_decode | 1.34375000000000e0 / 8.85832729412739e-2 / 8.04799974304438e-3 / 1.45462740625899e-1 / 1.44907283444861e-1 |
| Fixed | denoiser_00 | 5.31250000000000e-1 / 6.28632500401143e-2 / 6.14992653549806e-4 / 4.96441869366608e-2 / 4.95067319396320e-2 |
| Fixed | denoiser_04 | 2.50000000000000e-1 / 2.19788314930546e-2 / 1.07679369253710e-4 / 2.37827286668500e-2 / 2.35698092194201e-2 |
| Fixed | denoiser_07 | 1.17187500000000e-1 / 1.33781953748714e-2 / 4.11694428599230e-5 / 1.56180022869342e-2 / 1.52016698611792e-2 |
| Fixed (diagnostic) | denoiser_08 | 0.15625 / 0.02905787627619293 / 0.00021255649245788266 / 0.04028477706844343 / 0.04012388667907773 |
| Fixed | scheduler_00 | 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 |
| Fixed | scheduler_04 | 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 |
| Fixed | scheduler_07 | 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 |
| Fixed | scheduler_08 | 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 |
| Fixed | text_encoder | 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 |
| Fixed | vae_decode | 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 |

**Z-Image, boat**

| Comparison | Stage | Observed tuple |
| --- | --- | --- |
| Free | denoiser_00 | 6.36718750000000e-1 / 4.59933009216807e-2 / 3.80277292771791e-4 / 3.88200596425094e-2 / 3.84495346528118e-2 |
| Free (diagnostic) | denoiser_01 | 0.6875 / 0.06002604446436633 / 0.0007699446782084562 / 0.0739898012688331 / 0.07105618658782198 |
| Free (diagnostic) | denoiser_02 | 1.513671875 / 0.10315106026516904 / 0.002554310409679128 / 0.11593058531574024 / 0.11464824981357458 |
| Free (diagnostic) | denoiser_03 | 1.90625 / 0.10753204776004013 / 0.002745074613790477 / 0.12529560510299856 / 0.12400507268557509 |
| Free | denoiser_04 | 2.30273437500000e0 / 1.36225289288186e-1 / 4.65615821817134e-3 / 1.44855802668940e-1 / 1.44678691960302e-1 |
| Free (diagnostic) | denoiser_05 | 2.56640625 / 0.15693863089879548 / 0.006339690660878805 / 0.18438749193004972 / 0.18234707611593862 |
| Free (diagnostic) | denoiser_06 | 3.001953125 / 0.17190795733924671 / 0.007755994164242996 / 0.20597524364850292 / 0.2018727341555551 |
| Free | denoiser_07 | 3.76171875000000e0 / 2.20358361693933e-1 / 1.28621836105444e-2 / 2.75292217453045e-1 / 2.68071336360241e-1 |
| Free (diagnostic) | denoiser_08 | 4.3125 / 0.4585024482824281 / 0.06400306105402309 / 0.6747430070932888 / 0.6601286267197475 |
| Free (diagnostic) | final_image | 0.677734375 / 0.02506620584360383 / 0.0007363815497617443 / 0.04342421213757777 / 0.04339914223412689 |
| Free | scheduler_00 | 2.89417505264282e-2 / 2.09060535469034e-3 / 2.42335827671525e-6 / 3.53918199797975e-3 / 3.51003863140939e-3 |
| Free (diagnostic) | scheduler_01 | 0.053471244871616364 / 0.004131806353529252 / 1.047969520351355e-5 / 0.0063079957746835225 / 0.006262203552738093 |
| Free (diagnostic) | scheduler_02 | 0.12313267588615417 / 0.008921646734618 / 5.424209013038528e-5 / 0.012415798757790662 / 0.012377829424460217 |
| Free (diagnostic) | scheduler_03 | 0.24763238430023193 / 0.015577377468033435 / 0.00018375359762357046 / 0.02357203752659603 / 0.023543957575062422 |
| Free | scheduler_04 | 4.19116079807281e-1 / 2.60899544021156e-2 / 5.57476263123746e-4 / 4.42462876290748e-2 / 4.39244426527787e-2 |
| Free (diagnostic) | scheduler_05 | 0.7232455313205719 / 0.04358246017816767 / 0.0015379291000890971 / 0.0800758082550122 / 0.07942539636325475 |
| Free (diagnostic) | scheduler_06 | 1.2494511604309082 / 0.07254958866324752 / 0.0033969150604068465 / 0.1485222388339504 / 0.14805734562064937 |
| Free | scheduler_07 | 2.19112026691437e0 / 1.25709335398756e-1 / 5.98113802516831e-3 / 2.61279029401004e-1 / 2.56635549402787e-1 |
| Free | scheduler_08 | 2.19112026691437e0 / 1.25709335398756e-1 / 5.98113802516831e-3 / 2.61279029401004e-1 / 2.56635549402787e-1 |
| Free | text_encoder | 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 |
| Free | vae_decode | 1.35546875000000e0 / 5.01630040452307e-2 / 3.27418508831334e-3 / 8.17850496674796e-2 / 8.17606607316386e-2 |
| Fixed | denoiser_00 | 2.89062500000000e-1 / 2.68624397229880e-2 / 1.29376789963387e-4 / 2.09896341599485e-2 / 2.07335458437920e-2 |
| Fixed | denoiser_04 | 5.15625000000000e-1 / 2.55874864744220e-2 / 1.63251203462611e-4 / 2.69473303860104e-2 / 2.69359595528242e-2 |
| Fixed | denoiser_07 | 1.99218750000000e-1 / 1.51905557293115e-2 / 6.10096111169911e-5 / 1.65834839255147e-2 / 1.64406390598943e-2 |
| Fixed (diagnostic) | denoiser_08 | 0.25 / 0.030264653223149703 / 0.0002762251068686439 / 0.03993123402228432 / 0.03961850675976143 |
| Fixed | scheduler_00 | 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 |
| Fixed | scheduler_04 | 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 |
| Fixed | scheduler_07 | 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 |
| Fixed | scheduler_08 | 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 |
| Fixed | text_encoder | 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 |
| Fixed | vae_decode | 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 |

**Z-Image, pitcher**

| Comparison | Stage | Observed tuple |
| --- | --- | --- |
| Free | denoiser_00 | 9.23828125000000e-1 / 4.60215094339402e-2 / 3.43197436906917e-4 / 3.12602021129610e-2 / 3.10498258598334e-2 |
| Free (diagnostic) | denoiser_01 | 2.77734375 / 0.08848292789080744 / 0.0017067943537679708 / 0.10136712851116426 / 0.09715218836540725 |
| Free (diagnostic) | denoiser_02 | 3.109375 / 0.12344289384689995 / 0.003938995781302412 / 0.13544033421596932 / 0.13381274240829064 |
| Free (diagnostic) | denoiser_03 | 3.484375 / 0.1406327856401643 / 0.005006564968994542 / 0.1372822158646048 / 0.13701723766401558 |
| Free | denoiser_04 | 3.40625000000000e0 / 1.45744241591396e-1 / 5.49547980550813e-3 / 1.43782359585501e-1 / 1.43428340171081e-1 |
| Free (diagnostic) | denoiser_05 | 3.6796875 / 0.15163613930016773 / 0.006025062103819034 / 0.15258919352141487 / 0.1513713142765783 |
| Free (diagnostic) | denoiser_06 | 3.8203125 / 0.1577073367759613 / 0.006573780968025633 / 0.16246183394940591 / 0.1621955231367914 |
| Free | denoiser_07 | 4.06250000000000e0 / 1.85120550523349e-1 / 9.07437568453084e-3 / 2.13692579412755e-1 / 2.11096171083938e-1 |
| Free (diagnostic) | denoiser_08 | 4.34375 / 0.3224375405758168 / 0.030838673645108394 / 0.4940168504855666 / 0.48188563409987295 |
| Free (diagnostic) | final_image | 0.806640625 / 0.023737972118255273 / 0.0006446682285539129 / 0.03660594180613181 / 0.036594872885883076 |
| Free | scheduler_00 | 4.19921875000000e-2 / 2.09188750939125e-3 / 2.43084465334498e-6 / 3.24024787778458e-3 / 3.22718009318784e-3 |
| Free (diagnostic) | scheduler_01 | 0.1532670259475708 / 0.005432822050539918 / 1.796886402094522e-5 / 0.007924283764543781 / 0.007844015228950865 |
| Free (diagnostic) | scheduler_02 | 0.33373576402664185 / 0.011434283584276854 / 8.7034954293852e-5 / 0.016972206583457848 / 0.016929354324719648 |
| Free (diagnostic) | scheduler_03 | 0.5456085205078125 / 0.020822822348508598 / 0.0003146497364258094 / 0.030792318681203502 / 0.03075149655874998 |
| Free | scheduler_04 | 9.05686855316162e-1 / 3.42863204919838e-2 / 8.99963588803954e-4 / 5.10079250444151e-2 / 5.09769443816307e-2 |
| Free (diagnostic) | scheduler_05 | 1.4313565492630005 / 0.053305824047637874 / 0.002094542942427058 / 0.08584918867417576 / 0.08444347969877915 |
| Free (diagnostic) | scheduler_06 | 2.1532315611839294 / 0.08091254843238241 / 0.003810708460903922 / 0.13793128474026048 / 0.13453912800509327 |
| Free | scheduler_07 | 3.34015148878098e0 / 1.27198508375676e-1 / 5.57632101875205e-3 / 1.88587800338729e-1 / 1.87809344618316e-1 |
| Free | scheduler_08 | 3.34015148878098e0 / 1.27198508375676e-1 / 5.57632101875205e-3 / 1.88587800338729e-1 / 1.87809344618316e-1 |
| Free | text_encoder | 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 |
| Free | vae_decode | 1.61328125000000e0 / 4.74785659854847e-2 / 3.52490103366143e-3 / 8.65715051208096e-2 / 8.65115307416305e-2 |
| Fixed | denoiser_00 | 1.07421875000000e0 / 5.43694371502422e-2 / 4.74016670949706e-4 / 3.84859428905544e-2 / 3.83122394796228e-2 |
| Fixed | denoiser_04 | 1.30468750000000e0 / 2.12490348230608e-2 / 1.17064285334201e-4 / 2.25084376229390e-2 / 2.24350030234011e-2 |
| Fixed | denoiser_07 | 2.92968750000000e-1 / 1.31576325239255e-2 / 4.58804028730109e-5 / 1.47575896584186e-2 / 1.47314608636568e-2 |
| Fixed (diagnostic) | denoiser_08 | 0.6328125 / 0.022595579700999308 / 0.00015274706588053188 / 0.03177241629938651 / 0.031329023227921846 |
| Fixed | scheduler_00 | 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 |
| Fixed | scheduler_04 | 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 |
| Fixed | scheduler_07 | 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 |
| Fixed | scheduler_08 | 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 |
| Fixed | text_encoder | 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 |
| Fixed | vae_decode | 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 / 0.00000000000000e0 |

</details>

## G7c — Read-only MCP server

Candidate `f1c789e7f1f8bcf8bf77feab15b1ab1a490aca73` is ready for independent
review. The Engine uses [MCP 2025-11-25](https://modelcontextprotocol.io/specification/2025-11-25)
over stdio. The [MCP ADR](../adr/0018-read-only-mcp.md) records the exposed
tools, authorization boundary, evidence shape and dependency choice.
The reference Mac was an M5 Pro with 64 GiB memory, arm64 macOS 27.2.1
and Rust 1.99.1. GPU commands ran under `lockf -n -k "$RESUT_GPU_LOCK"`.

| Tier | Check | Result |
| --- | --- | --- |
| Pure | `cargo fmt --check`, `cargo clippy --locked --workspace --all-targets -- -D warnings` with defaults and with `--no-default-features`, and `cargo test --locked --workspace` | Passed. The workspace ran 53 tests, including 6 MCP tests and the existing schema conformance checks. No published Rust contract or schema changed. |
| Pure, stdio | Launch and negotiate, list five read-only tools, check both bundle revisions and unknown versions, reject malformed fixtures, traversal, symlink and hard-link escapes and arbitrary arguments | Passed. Long pages continued without dropping entries. Missing remained unavailable with null value and measured zero remained numeric. A concurrent writer replaced terminal job snapshots while the reader verified complete metric sets. |
| Reference GPU | All five [README opt-in commands](engine-development.md#development-checks) | Passed, including synthetic Metal, both G3a acceptance suites, Z-Image library checks, TF32-off FP32 replay and all five release daemon tests. The 573 G3a rows, including 555 gated values, matched the accepted G8a/G7b ledger byte for byte. Both models' serving PNG digests matched G7b. |
| Reference GPU, OBS-002 | Minimal and Observable generation without MCP and process kill during a job | The Minimal binary pair ran from a directory without `resut-mcp`. The no-MCP Observable controls passed. Job `job-0418daf9902a932cea807a4a0eaa3386` was observed running before MCP received SIGKILL and completed with the expected PNG. |
| Daemon stopped, MCP-001/005 | Read Engine and independent Benchmark evidence over stdio | An MCP client listed the five read tools, inspected the completed kill-test job, listed all 84 external trial manifests, read a measurement from one trial in each root and verified that trial's output SHA-256. |

The three external receipts use trial ID `2` in runs
`07dbb63b689ced4fb8471f720a19d0d3` (G8a Klein),
`ecf8259560938fb32114fff5e9a8d60a` (G8a Z-Image) and
`276c052610db3a27ac9ac5ddd7f8b659` (G7b Klein Minimal). They establish
compatibility with independent revision 2 exports. The MCP-006
investigation is assigned to Claude using the
[reviewer instructions](engine-development.md#read-only-mcp-evidence).

### OBS-008 paired measurement

The thresholds were committed in `a3bac0b` before measurement. The
[external harness](https://github.com/brampf/resut-engine/blob/swift-migration-evidence/tools/native/measure-mcp.rb) timed the public
`resut generate` call with a monotonic clock and sampled the daemon's
Darwin lifetime peak physical footprint after each trial. Each ABBA
comparison used a fresh daemon per block, one cold and five warm requests
per block, and ten warm observations per arm. Every arm used the same
clean Observable release with telemetry and profiling enabled and the
512² BF16 Klein pear request (4 steps, seed 42). The external harness
isolates MCP overhead with the same binary and uses the existing
Benchmark exports for interoperability.

| Arm | Warm median control → treatment (s) | Time Δ | Median daemon lifetime peak control → treatment (bytes) | Footprint Δ | Gate |
| --- | ---: | ---: | ---: | ---: | --- |
| Idle MCP | 2.91118 → 2.91589 | +0.16% | 9,812,040,580 → 9,812,433,784 | +0.0040% | Within ±2% on both metrics |
| Active MCP | 3.00540 → 2.99150 | −0.46% | 9,818,471,276 → 9,801,800,568 | −0.17% | Within +3% time and +2% footprint |

The active client completed 279 cycles over 30.417814 s, or 9.17
cycles per second against a target of 10. Each cycle read run context
and the recorded first denoising step of the most recent committed
snapshot. All 48 cohort PNGs, the Minimal smoke PNG and the kill-test
PNG matched the G7b 512² Klein digest
`ea30a005aeb5f92661b022af3609fb16c9bceb53cd80d43932051dd719d38be3`.
The G3a numerical ledger SHA-256 was
`483e315c081683dc1e684f7641bca4e13491628cc9a188c0aae8266765f3c93d`.

These point estimates cover the pinned workload and query cadence.
Engine jobs require a terminal CLI snapshot export. External evidence
revisions 1 and 2 do not define full request parameters, trial order or
cohort labels. MCP reports missing observations and withholds private
request content. Raw checks and measurements are retained in ignored
`build/g7c-checks/` and `build/g7c-accept/`. The stopped-daemon Engine
snapshot for the review is retained in `build/g7c-accept/kill/evidence/`.

## G7b — Instrumentation build variants and telemetry

G7b candidate `813f962` (Minimal, Standard, Observable and Research) is
ready for independent review. The initial sequential development run
triggered the warm-time stop declared in `48e30e1`. The reviewer decision
in `8964713` resumed verification under a paired acceptance gate. The comparison build was
G8a main `bba0e28`. Baseline and candidate were clean release builds.
The reference Mac was an M5 Pro with 64 GiB memory, arm64 macOS 27.2.1
(26B131) and Rust 1.99.1. GPU commands used `lockf -n -k "$RESUT_GPU_LOCK"`.

### Development measurements and stop

`tools/native/measure-daemon` ran one cold and five warm requests per
cohort through the public CLI and daemon, using the pinned 512² pear
workloads at 4 Klein and 9 Z-Image steps. The footprint column is the
maximum daemon lifetime physical footprint observed across all six
trials. The measured candidate contained no compiled collectors.
The baseline reported the pre-G7b Minimal label and still carried the
G8a allocator and host measurements.

| Build | Model | Cold (s) | Warm trials (s) | Median (s) | Warm Δ | Peak footprint (bytes) | Peak Δ |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| G8a main | Klein | 14.68 | 3.01, 2.99, 2.97, 2.99, 2.97 | 2.99 | — | 9,814,252,312 | — |
| G8a main | Z-Image | 25.89 | 6.95, 6.94, 6.98, 6.94, 7.01 | 6.95 | — | 22,206,741,816 | — |
| G7b Minimal | Klein | 15.07 | 2.92, 2.93, 2.93, 2.94, 2.94 | 2.93 | −2.01% | 9,807,993,696 | −0.06% |
| G7b Minimal | Z-Image | 26.69 | 7.06, 7.19, 7.24, 7.24, 7.15 | 7.19 | **+3.45%** | 22,214,933,768 | +0.04% |

The Z-Image warm ceiling was 7.089 s (6.95 s × 1.02). The observed
median exceeded it by 0.101 s. Both Minimal cohorts had normal memory
pressure and no swap growth between their start and end samples.
These sequential Engine development runs triggered the original stop.

- Klein PNG SHA-256, all baseline and Minimal trials
  `ea30a005aeb5f92661b022af3609fb16c9bceb53cd80d43932051dd719d38be3`.
- Z-Image PNG SHA-256, all baseline and Minimal trials
  `c7d299fe64acc9ccd864c67b10e89c03226020bf5cca24bf0ba97395f6098be8`.
- G8a daemon SHA-256
  `766e6dc47dd288d997d969c4c15c192105c159c62cc642c612d8e8910befca1d`.
- G7b Minimal daemon SHA-256
  `ea96769ae776576da1dc357c5f6983f7d9b6ecfa758e8f1a6b2e6635410d38e0`.

### Checks at the initial stop

| Candidate | Tier | Result |
| --- | --- | --- |
| `813f962` | Pure | Formatting, all-target Clippy for all four feature sets and workspace tests passed. |
| `813f962` | Release build | All four variants reported the same clean commit and their expected feature flags. CLI digests matched external SHA-256 checks. The normal/build dependency package sets matched. Minimal had no Engine telemetry or pipeline trace symbols, optional swap query or MLX memory-query/reset symbols. The Standard daemon supplied positive controls. Core pressure checks, deadlines, cache configuration and MLX internal accounting remain. |
| `813f962` | Public GPU, focused | The observability fixture passed in Minimal, Observable and Research. It exercised generation without MCP, collector switches, sampling, event drops, output identity and the saturated Research terminal event. |
| `beaabe6` | GPU | All five README commands passed, including both 2048² daemon fits, the Z-Image FP32 witness and both G3a model suites. All 573 G3a numerical rows matched G8a byte for byte, including 555 gated values. |

The patch after `beaabe6` capped the trace for the existing terminal frame
and moved the optional swap query out of the core pressure check. The
full GPU suite rerun on `813f962`, the Standard, Observable and Research
overhead cohorts and their 512² PNG comparisons, and reviewer-owned
paired Benchmark runs remain pending at the stop. The
[README build matrix](engine-development.md#observability) defines the four exact
release builds for review when resumed. [ADR 0017](../adr/0017-observability-builds.md)
documents the runtime configuration, host timing boundaries and unavailable
Metal device timing, individual allocator lifetimes and serving-time
reference deltas.

### Resumed interleaved development check

The reviewer corrected the authoritative budgets in `8964713` after finding
roughly 2% spread between identical-build warm medians at n=10. The reviewer
owns the paired Benchmark ABBA comparison against G8a main `bba0e28`.
Minimal and Standard must stay at or below +3% warm median and +2% peak
daemon physical footprint. Observable and Research are informational.
The paired Benchmark supersedes the earlier sequential stop as the
acceptance decision.

The Engine re-check used the same clean binaries and 512² Z-Image pear
request as the sequential run. It held `$RESUT_GPU_LOCK` across A1, B1,
B2 and A2. Each block started and stopped a separate daemon and ran
one cold plus five warm requests. A is G8a main and B is G7b Minimal.
The pooled median uses the ten warm requests per build.

| Block | Warm trials (s) | Warm median (s) | Peak daemon footprint (bytes) |
| --- | --- | ---: | ---: |
| A1 | 6.82, 6.89, 7.03, 7.02, 7.06 | 7.02 | 22,209,166,648 |
| B1 | 6.97, 7.08, 7.15, 7.22, 7.24 | 7.15 | 22,208,429,368 |
| B2 | 7.02, 7.01, 7.11, 7.56, 8.23 | 7.11 | 22,214,622,472 |
| A2 | 6.93, 6.93, 6.86, 6.92, 6.87 | 6.92 | 22,212,590,904 |

The pooled warm medians were **6.925 s → 7.130 s (+2.96%)**. Peak
footprint across the two blocks per build rose 0.01%. All 24 PNGs
matched the baseline SHA-256. Start and end samples recorded normal
memory pressure and no swap growth in each block. This development
measurement remained below the +3% diagnostic trigger. The reviewer-owned
paired Benchmark verdict remains pending.

### Standard, Observable and Research development cohorts

Each clean candidate build `813f962` ran one cold and five warm requests
per model under `$RESUT_GPU_LOCK`. Standard enabled telemetry, Observable
enabled telemetry and host profiling, and Research also opted into tensor
diagnostics. Every job was sampled with a 128-event trace capacity.
Each row compares with the corresponding earlier sequential G8a control.
All 36 PNG hashes matched their model's G8a SHA-256 listed above.

| Build | Model | Cold (s) | Warm median (s) | Warm Δ | Peak footprint (bytes) | Peak Δ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Standard | Klein | 14.57 | 2.95 | −1.34% | 9,811,204,936 | −0.03% |
| Standard | Z-Image | 26.04 | 6.95 | 0.00% | 22,200,990,864 | −0.03% |
| Observable | Klein | 14.85 | 3.01 | +0.67% | 9,821,264,688 | +0.07% |
| Observable | Z-Image | 26.63 | 7.25 | +4.32% | 22,446,292,256 | +1.08% |
| Research | Klein | 15.40 | 3.01 | +0.67% | 9,830,374,192 | +0.16% |
| Research | Z-Image | 26.95 | 7.28 | +4.75% | 22,205,103,320 | −0.01% |

### Final candidate verification

All five README GPU commands passed on clean product candidate `813f962`
under the shared lock. Synthetic BF16 Metal arithmetic, both G3a model
suites, Z-Image library checks, the TF32-disabled FP32 witness and all
five public daemon tests ran. Both 2048² explicit-budget runs passed.
The two G3a suites matched 573 G8a numerical rows byte for byte, including
all 555 gated values. The combined metric digest is
`483e315c081683dc1e684f7641bca4e13491628cc9a188c0aae8266765f3c93d`.

The G8a CLI also decoded a diagnostics-enabled Research daemon result
through the existing revision 1 contract. The private directory, socket
and SQLite file modes were verified, and the aged test job and its
diagnostic result expired on daemon restart.

The reviewer owns paired Benchmark acceptance. Use the exact build
commands in the [G7b record](https://github.com/brampf/resut-engine/blob/80d4d4f26e75ce8aa910667b29e450e4df78ea5e/PLAN.md#g7b--instrumentation-build-variants-and-telemetry-obs-001009)
to build from `813f962`.

## G8a BF16 memory reduction

The implementation branch started at `4bc95a1` and recorded the D3
thresholds in `187e8e9`. The [measurement procedure](engine-development.md#generate-the-pear-workload-through-the-cli)
is in `d4d78bc`. It samples the daemon lifetime physical footprint and
the job's MLX counters separately. The cohort has one cold job and five
warm jobs on the reference Mac (M5 Pro, 64 GiB, arm64 macOS 27.2.1
build 26B131, Rust 1.99.1).

| Tier | Command or check | Result |
| --- | --- | --- |
| Build | `. ./tools/native/env.sh`, `cargo build --locked --release -p resut` | Passed on `4bc95a1` product code. |
| Pure | `cargo fmt --check`, `cargo clippy --locked --workspace --all-targets -- -D warnings`, `cargo test --locked --workspace` | Passed on the same product code. |
| Measurement tooling | `sh -n tools/native/measure-daemon`, strict C17 compiler checks, mock CLI and local synthetic Unix peer | Passed. The mock produced a build row and six trial rows and exercised Darwin's lifetime footprint query. |
| GPU baseline | `lockf -n -k "$RESUT_GPU_LOCK" sh tools/native/measure-daemon MODEL build/g8a-baseline` | Both cohorts completed after restoration of the shared lock. The lock identity stayed constant. |

### Baseline on `4bc95a1`

Built from a clean detached checkout with the release command above. Copied
the siblings `resut` and `resutd` into `build/g8a-baseline` and switched
back to the milestone branch to run the measurement script. Both receipts
reported `4bc95a1` and `dirty=false`. Each cohort returned the same PNG SHA-256
on all six requests. The physical-footprint high-water mark was reached
in the cold request for both models. Byte counters are exact.

| Model, workload | Cold time (s) | Warm times (s) | Median (s) | Lifetime footprint (bytes) | MLX load peak / job peak (bytes) | MLX end active / cache (bytes) | Estimated peak (bytes) |
| --- | ---: | --- | ---: | ---: | --- | --- | ---: |
| Z-Image, 512², 9 steps | 27.39 | 7.81, 7.60, 7.61, 7.66, 7.65 | 7.65 | 22,509,894,896 | 20,252,043,398 / 22,628,068,758 | 20,252,043,398 / 536,870,912 | 25,557,913,030 |
| Klein, 512², 4 steps | 14.17 | 3.32, 3.52, 3.36, 3.41, 3.54 | 3.41 | 16,341,363,752 | 14,078,506,566 / 16,462,658,390 | 14,078,506,566 / 536,870,912 | 18,310,629,830 |

- Z-Image pear PNG SHA-256 `c7d299fe64acc9ccd864c67b10e89c03226020bf5cca24bf0ba97395f6098be8`.
- Klein pear PNG SHA-256 `ea30a005aeb5f92661b022af3609fb16c9bceb53cd80d43932051dd719d38be3`.

The Benchmark build-versus-build comparison belongs to the reviewer.

### Peak attribution and trials

Temporary probes logged MLX active bytes, interval peak and cache after
the cold load and each evaluated text, denoiser, scheduler, VAE and PNG
boundary. The probe reset the counter between intervals and reproduced
the baseline PNG. These interval counters are diagnostic.

| Phase | Maximum MLX interval peak (bytes) | Maximum end active (bytes) |
| --- | ---: | ---: |
| Weight load | 14,078,506,566 | 14,078,506,566 |
| Text encoder | 14,294,384,208 | 14,094,497,350 |
| Denoiser | 14,956,045,910 | 14,103,959,120 |
| Scheduler | 14,089,254,474 | 14,089,254,474 |
| VAE | 16,462,658,390 | 14,155,845,958 |
| PNG | 14,088,730,198 | 14,078,768,710 |

Klein materialized about 5.80 GiB of text weights, 7.22 GiB of denoiser
weights and 0.09 GiB of VAE weights. The 2.22 GiB above the cold weight
allocation peaked inside VAE decode. Denoising and PNG conversion
released their large intermediates by their stage boundaries. Removing
all VAE workspace would still leave 13.11 GiB of anonymous weights.

| Hypothesis | Observed result | Decision |
| --- | --- | --- |
| Disable the allocator cache | Klein peak 15,532,763,960 bytes (14.47 GiB). Cold 13.91 s, warm median 3.24 s. End cache zero, MLX peak and PNG hash unchanged. | Reverted. The footprint exceeds D3. |
| Map the text encoder's weights from the existing files | A synthetic 128 MiB Metal buffer used a read-only mapping. Touching the pages and creating the buffer increased process footprint by 81,016 bytes, and copying through Metal increased it by 50,430,096 bytes over the starting footprint. The pinned MLX managed-array constructor separately reused the mapped pointer and read an offset view on the GPU. | Proceeded to Klein mapping, leaving the cache at 512 MiB. |
| Map Klein text weights with a prototype loader | Peak 9,896,795,000 bytes (9.22 GiB). Cold 13.91 s, warm median 3.34 s. All six PNG hashes matched the baseline. MLX load and job peaks rose by 2,310,592 bytes from the page prefixes. | Kept the storage approach with the store's checked header parser and read-only shard handles. |

The integrated loader initially stopped the G3a harness before numerical
evaluation because the harness passed a store path containing parent
components. The harness now resolves the repository root before creating
that path. The mapped view introduces a weight-loading operation, so both
frozen suites and admission peaks are re-run. Rotary alignment stays outside
the candidate to isolate the weight representation change.

The clean mapped build `829d0ff` with the original 512 MiB cache reached
10,113,457,040 bytes (9.42 GiB) and 3.17 s warm median for Klein. Z-Image's
PNG and MLX counters were unchanged, and its 7.53 s median met the timing
bar. Its daemon lifetime peak of 22,518,447,392 bytes exceeded the strict
Z-Image baseline by 8,552,496 bytes. That build was insufficient for D3.
The workspace boundary check also caught a store dependency in the shared
MLX crate. The mapped loader now lives in the Klein adapter, preserving the
shared crate's model and store independence.

The final trial keeps the mapped weights and lowers the shared cache cap
by 128 MiB to 384 MiB. It meets both models' footprint and timing targets
and preserves the default-budget admissible-size boundaries.

### Candidate `37447eb`

The release build reported `dirty=false` for both cohorts. The test machine
used Xcode 27.2 (27B52) and the existing MLX 0.32.2 via mlx-rs 0.34.0.
Cold time covers the first generation after starting a new daemon, with the
OS page cache in its ordinary state. The lifetime peak includes all six jobs.
End active, cache, job peak and estimate were constant within each cohort.
Every PNG hash matched
that model's baseline.

| Model | Cold time (s) | Warm times (s) | Warm median (s) | Cold footprint (bytes) | Lifetime footprint (bytes) | MLX load peak / job peak (bytes) | MLX end active / cache (bytes) | Estimated peak (bytes) |
| --- | ---: | --- | ---: | ---: | ---: | --- | --- | ---: |
| Z-Image | 25.72 | 6.84, 6.85, 6.96, 7.11, 7.12 | 6.96 | 22,206,332,168 | 22,218,226,976 | 20,252,043,398 / 22,628,068,758 | 20,252,043,398 / 273,940,624 | 25,423,695,302 |
| Klein | 14.57 | 2.91, 2.88, 2.87, 2.89, 2.94 | 2.89 | 9,797,557,136 | 9,805,061,032 | 14,080,817,158 / 16,464,968,982 | 14,080,817,158 / 281,804,944 | 18,181,654,982 |

Klein lifetime footprint fell 40.0%, from 15.22 to 9.13 GiB, below the
11.1 GiB ceiling. Its warm median fell from 3.41 to 2.89 s,
below the 3.468 s ceiling. Z-Image fell from 20.96 to 20.69 GiB and
from 7.65 to 6.96 s. For both cohorts every measured MLX peak and
lifetime footprint fit within the admission estimate.

| Tier | Command or check | Result |
| --- | --- | --- |
| Pure | `cargo fmt --check`, `cargo clippy --locked --workspace --all-targets -- -D warnings`, `cargo test --locked --workspace` | Passed. 45 passed and 12 opt-ins were ignored. The mapped BF16 regression exercised an unaligned file offset and an array that outlives the source file handle. |
| Synthetic GPU | README FLUX `--test gpu` opt-in | Metal BF16 matmul and Euler passed. |
| Model GPU | README FLUX and Z-Image `--test model` opt-in | Both schema 5 acceptances, FLUX store smoke and metric sanity test passed. The two G3a logs matched `4bc95a1` byte for byte across 573 numerical rows, including 555 gated values. |
| Model GPU diagnostics | README Z-Image `--lib` opt-in and separate `MLX_ENABLE_TF32=0` FP32 witness | Both default-setting diagnostics, the pure position check and the TF32-disabled FP32 replay passed. |
| Public model and lifecycle | README release `--test daemon public_` opt-in | All four passed, including admission refusal, single and dual residency, queueing, cancellation, crash recovery and both 2048² jobs. |

The gated rows are 135 trajectory and 120 teacher-forced checks for
Klein and 150 trajectory and 150 teacher-forced checks for Z-Image.
The remaining rows are 15 non-gating denoiser metrics and three decoder
input diagnostics. Exact input checks passed in both builds. The schema
5 tolerance file retained its recorded SHA-256.

Selected MLX high-water marks from the public daemon suite show the
admission envelope with the 384 MiB cache allowance and Klein's 5 MiB
mapping-prefix reserve. Every measurement in the suite was below its
estimate.

| Model and size | Measured MLX peak (bytes) | Admission estimate (bytes) |
| --- | ---: | ---: |
| Klein 256² | 14,990,542,370 | 16,215,574,982 |
| Klein 256² with Z-Image retained | 35,242,585,768 | 36,467,693,452 |
| Z-Image 256² with Klein retained | 35,234,754,216 | 37,536,192,396 |
| Klein 1024² | 23,374,086,432 | 26,045,974,982 |
| Klein 1536² | 34,955,952,416 | 39,153,174,982 |
| Z-Image 1536² | 41,115,906,464 | 46,395,215,302 |
| Klein 2048², 56 GiB budget | 51,211,714,848 | 57,503,254,982 |
| Z-Image 2048², 61 GiB budget | 57,368,916,384 | 64,745,295,302 |

Default-budget capability maxima stayed at 1888² for Klein and 1680²
for Z-Image. A Z-Image 1696² request was refused before queueing or
allocation with a 51,566,415,302-byte solo estimate against a
51,539,607,552-byte budget. Observed system memory pressure was normal
at the public suite's check-ins.

For review, build each clean revision in the Engine checkout from the
pinned native environment. Copy each executable pair before switching
revisions so the matching `resutd` remains next to its CLI.

```sh
git switch --detach 4bc95a1
. ./tools/native/env.sh
cargo build --locked --release -p resut
mkdir -p build/g8a-baseline
cp build/target/release/resut build/target/release/resutd build/g8a-baseline/
git switch --detach 37447eb
. ./tools/native/env.sh
cargo build --locked --release -p resut
mkdir -p build/g8a-candidate
cp build/target/release/resut build/target/release/resutd build/g8a-candidate/
```

The process-footprint and timing results apply to the pinned 512² pear
workloads on this reference Mac. The reviewer owns independent Benchmark
build-versus-build verification.

## G7a store, evidence and lease interfaces

Candidate `a931262be39b4b0b55a7beeade292db8138c466f` ran on the
reference Apple M5 Pro with 64 GiB, arm64 macOS 27.2.1 (26B131), Xcode
27.2 (27B52), Rust 1.99.1 and MLX 0.32.2 via mlx-rs 0.34.0. All model
and Metal runs used `RESUT_GPU_TESTS=1` and held the shared GPU lock.
The G5a and G6a stores and the G3a handoff were read-only inputs.

| Tier | Command or check | Result |
| --- | --- | --- |
| Pure | `cargo fmt --check`, `cargo clippy --locked --workspace --all-targets -- -D warnings`, `cargo test --locked --workspace` | Passed. 44 tests passed and 12 opt-ins were ignored. |
| Store receipts | `cargo test --locked -p resut --test model_cli -- --include-ignored` with `RESUT_G5A_EVIDENCE` and `RESUT_G6A_EVIDENCE` | All six passed, including validation of both retained import and conversion receipts. |
| Synthetic GPU | `cargo test --locked -p resut-flux --test gpu -- --include-ignored --nocapture` | Metal BF16 matmul and Euler passed. |
| Model numerical | `cargo test --locked -p resut-flux -p resut-z-image --test model -- --include-ignored --nocapture --test-threads=1` | FLUX store smoke and both G3a acceptances passed. |
| Model diagnostics | `cargo test --locked -p resut-z-image --lib -- --include-ignored --nocapture --test-threads=1` | Both diagnostics ran at default MLX settings. The isolated TF32-disabled FP32 replay is recorded below. |
| Public model and lifecycle | `cargo test --locked --release -p resut --test daemon public_ -- --include-ignored --nocapture --test-threads=1` | All four passed, including the measurement lease during FLUX and Z-Image generation and both explicit-budget 2048² runs. |

The small synthetic store fixtures exercised a real same-volume APFS clone
and injected cross-volume and unsupported clone failures to test byte
copy and digest rejection. They checked 0400 sealing and proved that
rewriting and unlinking the source leaves the stored payload intact.
The receipt fixtures checked a same-length corruption, inode replacement,
and a forced rehash despite a matching receipt. The pure lifecycle
fixture observed retryable deferral of activation, drain, stop and
alternate-store mutation, then checked holder crash and monotonic TTL
expiry. The one-connection regression reproduced a refusal on the initial
commit and passed after the measurement holder took a separate slot.
The release fixture observed the lease with one request running and two
queued, and after all three had completed.

The release CLI reported the candidate commit with `dirty=false`.
`/usr/bin/time -p resut model list --json --store-root "$PWD/build/g6a-model-store"`
took 30.37 s with an empty receipt cache. The three warm invocations took
0.26 s, 0.01 s and 0.02 s, respectively. `--rehash` took 30.10 s and
produced identical JSON. A warm
Z-Image inspection took 0.01 s. The receipt cache was in a separate
temporary data root. The verified store's lock inode, times and mode
matched before and after the probes.

Under the default 48 GiB budget, capabilities reported
`admissible_max_square` of 1888 for FLUX and 1680 for Z-Image, with
static model limits of 2048 for both. The next Z-Image multiple (1696)
was refused through generation admission. Both 2048² requests were
admitted and generated valid PNGs at the explicit 56 GiB and 61 GiB
budgets respectively.

### G3a numerical replay

FLUX passed 135 trajectory and 120 teacher-forced gates. Z-Image passed
the exact checks, 150 trajectory and 150 teacher-forced gates and reported
15 non-gating diagnostics. All 555 logged gating metric lines matched the
G6c replay at the recorded precision, including the three borderline
observations. The freeze remains schema 5 with SHA-256
`34d995368c5d3f504f8d4743e8dbb64453eb4f72c285ab8468037cba0d2a234a`.

### FP32 witness with TF32 disabled

A fresh process replayed Z-Image's first FP32 denoiser evaluation from the
original shards against the G3a FP32 inputs and output. It ran under the
GPU lock with `MLX_ENABLE_TF32=0` using
`cargo test --locked -p resut-z-image --lib fp32_denoiser_witness -- --include-ignored --nocapture`.
Peak MLX allocation was 26,104,930,596 bytes. The paired default replay left
`MLX_ENABLE_TF32` unset. This diagnostic is outside the frozen BF16 gates.

| Case | Default RMSE | TF32-off RMSE | TF32-off cosine distance | TF32-off max absolute error |
| --- | ---: | ---: | ---: | ---: |
| pear | 2.03607755894021e-3 | 9.51303329389720e-6 | 1.40607525622727e-11 | 9.50098037719727e-5 |
| boat | 2.35049650331051e-3 | 3.35549736546004e-6 | 2.03426164802067e-12 | 4.48673963546753e-5 |
| pitcher | 5.53400073673629e-3 | 1.91238459244674e-5 | 5.89660542615889e-11 | 3.15353274345398e-4 |

### Evidence bundle compatibility

The Engine-owned revision 2 fixtures passed both the Rust decoder and an
independent JSON Schema Draft 2020-12 validator. They cover Engine and
non-Engine identities, missing or conflicting producer fields and invalid
digests. Revision 1 remains valid and the multi-revision decoder reports
future revisions as unsupported. The conformance corpus and schemas are
linked from the [public schema documentation](../../schemas/README.md#external-evidence).
The separately produced and validated Benchmark fixture remains a
cross-project acceptance item.

### Claude review follow-up (2026-12-08)

Candidate `cdf614b3f62be9e4d79642a63f4a78eee6142925` addresses the
review of `c212ee1`. The updated revision 2 fixtures accept external
manifests without a job ID and reject Engine manifests missing
`producer.job_id` and external manifests carrying it. Both the Rust
decoder and the independent Draft 2020-12 validator passed these cases.

`cargo fmt --check`, `cargo clippy --locked --workspace --all-targets -- -D warnings`
and `cargo test --locked --workspace` passed on the follow-up. The
workspace run passed 44 tests and reported 12 ignored opt-ins. The
follow-up is scoped to the evidence contract and documentation. The
Metal and store receipt results above are from `a931262`.

## G6c two-model daemon serving

Candidate `fd9801f2f30f9bb76363d0049b480df65b17bc32`. The reference host was
an Apple M5 Pro with 64 GiB, arm64 macOS 27.2.1 (26B131), Rust 1.99.1,
Xcode 27.2 (27B52) and MLX 0.32.2 through mlx-rs 0.34.0. Tests used the
offline native environment. GPU commands held the shared `gpu.lock`.
The release CLI reported the candidate commit with `dirty=false`.
The two-model daemon tests read the verified G6a store. The retained G5a store also
served the legacy FLUX and model smoke tests.

| Tier | Check | Result |
| --- | --- | --- |
| Pure | `cargo fmt --check`, `cargo clippy --locked --workspace --all-targets -- -D warnings`, `cargo test --locked --workspace` | Passed. 37 tests passed and 12 opt-ins were ignored. |
| Synthetic GPU | `cargo test --locked -p resut-flux --test gpu -- --include-ignored --nocapture` | Passed BF16 Metal matmul and Euler. |
| Model numerical | `cargo test --locked -p resut-flux -p resut-z-image --test model -- --include-ignored --nocapture --test-threads=1` | Passed the FLUX store smoke test and both G3a acceptance runners (AT-02). |
| GPU diagnostic | `cargo test --locked -p resut-z-image --lib -- --include-ignored --nocapture --test-threads=1` | Ran the existing FP32 witness and R1 fingerprint diagnostics with default MLX settings. |
| Model public | `cargo test --locked --release -p resut --test daemon public_ -- --include-ignored --nocapture --test-threads=1` | Passed the existing FLUX lifecycle test, two-model CLI acceptance and both explicit-budget 2048 tests (AT-01, AT-03, AT-04, AT-05). |

All GPU and model commands used `RESUT_GPU_TESTS=1`. The frozen schema 5
tolerances keep SHA-256
`34d995368c5d3f504f8d4743e8dbb64453eb4f72c285ab8468037cba0d2a234a`.
The FLUX fixture run passed 135 trajectory and 120 teacher-forced checks.
Z-Image passed the exact checks, 150 trajectory gates and 150 teacher-forced
gates, with 15 non-gating trajectory diagnostics. The FP32 witness and R1
fingerprint differences are diagnostic.

FLUX pear image cosine distance was 7.2292849574e-4 against 7.2832944684e-4 (0.74% headroom).
FLUX boat text cosine distance was 7.6323717846e-5 against 7.9011725679e-5 (3.40%).
Z-Image pitcher text p99 channel-relative L₂ was
4.47007827609519e-2 against 4.63331038797921e-2 (3.52%).

Through separate `resut` processes, the release test produced valid PNGs
for both models. It observed one running FLUX job and two FIFO waiters
requesting Z-Image and FLUX, verified combined residency and reuse, and
cancelled a queued Z-Image job. It cancelled an active switch at
`model_load` after FLUX had been unloaded, then generated another Z-Image
PNG successfully. After a controlled daemon kill during the switch back
to FLUX, the active FLUX job and queued Z-Image job returned
`interrupted` after restart. The previously committed PNG survived.
Independent Z-Image generations with seed `000000000000002a` produced
the same PNG bytes, SHA-256
`288d8b89411af7fbe2e81a3ded4ffda7ed6f5b00ee8360012c4fe05e15a6f3d5`.

The allocator measurements cover active MLX allocations. The plan adds
full converted weights, a shape-dependent workspace allowance and a
512 MiB cache allowance. The working envelope uses 10,000 bytes per
requested image location with a fixed 1 GiB FLUX or 2 GiB Z-Image reserve.
Measured increases above the full weight bytes were about 8,850 bytes per
image location at 1536 and 2048 for both. The estimates leave room for
non-weight work and the cache. [Residency and seed decision](../adr/0015-two-model-serving.md).

| CLI workload | Residency or budget | Measured MLX peak (bytes) | Estimated peak (bytes) |
| --- | --- | ---: | ---: |
| FLUX 256² | Cold | 14,988,231,778 | 16,344,549,830 |
| Z-Image 256² | Cold with FLUX retained | 35,232,476,392 | 37,670,410,124 |
| FLUX 256² | Warm with Z-Image retained | 35,240,307,944 | 36,596,668,300 |
| Z-Image 256² | Warm with FLUX retained | 35,232,476,392 | 37,670,410,124 |
| FLUX 1024² | Warm | 23,371,775,840 | 26,174,949,830 |
| FLUX 1536² | After unloading Z-Image | 34,953,641,824 | 39,282,149,830 |
| Z-Image 1536² | Cold after switch cancellation | 41,115,906,464 | 46,529,433,030 |
| FLUX 2048² | Cold, 56 GiB budget | 51,209,404,256 | 57,632,229,830 |
| Z-Image 2048² | Cold, 61 GiB budget | 57,368,916,384 | 64,879,513,030 |

**2048 decision.** Keep 2048 in capabilities and retain refusal at the
default 48 GiB budget. At 2048, the FLUX active peak alone leaves about
315 MiB at the default, less than the allocator cache allowance. The
Z-Image active peak alone exceeds that budget. Both produced a valid
2048 PNG when the explicit budget covered the conservative estimate.
At the default budget with both models resident, Z-Image 2048 required
64,879,513,030 bytes alone or 78,958,090,124 bytes with FLUX retained.
It was refused before queuing. The following FLUX 1536 request unloaded
Z-Image, succeeded under budget and recorded the unload in its plan.

| Serving check | Pressure before/after | System swap used before/after (MiB) |
| --- | --- | ---: |
| Alternating-model CLI run | 1 → 1 | 5,579.88 → 5,499.88 |
| Standalone Z-Image 2048² | 1 → 1 | 5,499.88 → 4,775.69 |

Both runs ended at normal pressure with swap usage below their starting
levels. A preliminary combined FLUX and Z-Image AT-02 replay increased
system swap from 4,410.88 to 5,725.62 MiB while pressure stayed at 1.
That replay included both models and the local reference tensors. The
host-wide counter could not attribute the increase to either model.
This is a finding for the reviewer's Z-Image timing baseline
(`build/g6c-at02-host.log`).

External CLI-only
cold, warm and switch timing and process-memory measurement remains with
the independent reviewer. [Reviewer workload commands](engine-development.md#generate-the-pear-workload-through-the-cli).
Local command logs are in `build/g6c-final-*.log`. Physical memory-pressure
and disk-full stress remain outside G6c.

## G6b schema 5 decision and acceptance

Candidate `764b972fb5f718d12348fbe47a36748b6849dc28` is ready for independent review.
On 2026-12-06 the user decided “Widen both, freeze all.” The approved
[schema 5 tolerances](tolerances.toml) have SHA-256
`34d995368c5d3f504f8d4743e8dbb64453eb4f72c285ab8468037cba0d2a234a`.

| Boat maximum absolute error | Measured | Schema 4 bound | Schema 5 bound | Headroom |
| --- | ---: | ---: | ---: | ---: |
| `denoiser_00` | 0.2734375 | 0.269504189491272 | 0.3418 | 20.00% |
| `scheduler_00` | 0.012428998947143555 | 0.012250244617462158 | 0.01554 | 20.02% |

The bounds round up from 1.25 times the measured values. The user also
froze the ten [round-3 teacher-forced stages](#revised-teacher-forced-proposals).
All 150 fixed-input metrics gate, including `denoiser_08`. The four
teacher-forced scheduler stages use exact zero. In the free trajectory,
`denoiser_08` remains diagnostic because the Euler multiplier is zero.

| Tier | Check | Result |
| --- | --- | --- |
| Pure | `cargo fmt --check`, `cargo clippy --locked --workspace -- -D warnings`, `cargo clippy --locked --workspace --all-targets -- -D warnings` | Passed. |
| Pure | `cargo test --locked --workspace` | 35 passed and nine opt-ins were ignored. |
| Model GPU | `RESUT_GPU_TESTS=1 cargo test --locked -p resut-flux -p resut-z-image --test model g3a_reference_acceptance -- --ignored --nocapture` | Passed on the reference M5 Pro with 64 GiB. FLUX passed 135 trajectory and 120 teacher-forced checks. Z-Image passed all exact checks, 150 trajectory gates and 150 teacher-forced gates, and reported 15 non-gating diagnostics. |

All compared metric values reproduced at logged precision. The
Z-Image pitcher text p99 channel-relative L₂ pass had 3.52% headroom.
FLUX retained its 0.74% pear image and 3.40% boat text cosine margins.
The FP32 witness residual for boat and pitcher remains an open
research question. The schema 5 run is in `build/g6b-round4-model.log`.

## G6b bisect and final verification


Candidate `fb75efb3ada9808a2e1ddcbac1aea8e71418aca8` follows the
second changes-required review of `fd5446d` and `fa6463d`. The complete run passed 148 of 150 Z-Image trajectory metrics and
every exact check. Both remaining misses involve the first boat
denoiser prediction and its resulting scheduler update under schema 4.

### Isolated G3a trajectories

Every variant starts with the `db53342` arithmetic and uses the same
verified G6a BF16 conversion and original G3a tensors. Each model run
measured 150 gating trajectory metrics, 15 final-denoiser diagnostics
and 150 teacher-forced metrics across pear, boat and pitcher.
The other-changes control retains the sharding constant, observer
boundaries, dtype checks, layout extraction and diagnostic replay.
It uses the original arithmetic, including the unrounded decoder
shift, and therefore omits the decoder-input equality assertion in
that control only. Documentation and opt-in R1 diagnostics do not
execute in the G3a model test.

Case values are ordered pear / boat / pitcher. Minimum headroom is
the smallest `100 × (1 − measured / frozen bound)` across each case's
50 gating metrics. A negative margin indicates a miss.

| Change from baseline | Misses, total (pear / boat / pitcher) | Minimum headroom per case | Fixed-input denoiser 00 cosine per case |
| --- | ---: | --- | --- |
| Baseline `db53342` | 6 (0 / 6 / 0) | +11.18% / -13.33% / +3.52% | 0.00011814 / 0.00010808 / 0.001937 |
| Decoder shift only | 6 (0 / 6 / 0) | +11.29% / -13.33% / +3.52% | 0.00011814 / 0.00010808 / 0.001937 |
| All single-row biased maps | 2 (0 / 2 / 0) | +13.43% / -33.35% / +3.52% | 0.00020971 / 7.2138e-05 / 0.0021166 |
| Timestep MLP only | 29 (29 / 0 / 0) | -115.87% / +7.24% / +3.52% | 7.1791e-05 / 7.8166e-05 / 0.0019122 |
| Modulation only | 2 (0 / 2 / 0) | +13.43% / -7.26% / +3.52% | 0.00013088 / 7.202e-05 / 0.0015201 |
| FP32 rotary angle only | 10 (0 / 10 / 0) | +13.43% / -46.25% / +3.52% | 0.00019521 / 0.0001338 / 0.0018284 |
| Batched affine only | 2 (2 / 0 / 0) | -9.89% / +9.17% / +3.52% | 0.00016759 / 6.4111e-05 / 0.00033008 |
| Other changes control | 6 (0 / 6 / 0) | +11.18% / -13.33% / +3.52% | 0.00011814 / 0.00010808 / 0.001937 |
| Both affine groups, original rotary | 2 (0 / 2 / 0) | +13.43% / -1.46% / +3.52% | 6.02e-05 / 2.2716e-05 / 0.00022564 |
| Prior combined review `fd5446d` | 46 (40 / 6 / 0) | -220.99% / -47.84% / +3.52% | 0.00023689 / 2.4905e-05 / 0.00013601 |
| Final candidate with exact decoder shift | 2 (0 / 2 / 0) | +13.43% / -1.46% / +3.52% | 6.02e-05 / 2.2716e-05 / 0.00022564 |

The decoder shift changes only the 30 raw-decode and image metrics.
It reproduces every G3a decoder input word on the recorded final
scheduler samples. The other-changes control reproduced all 150
gating and 150 teacher-forced measurements at logged precision and
supports retaining the observer, helper extraction and replay checks.

Rotary rounding alone increased boat misses from six to ten and
worsened the minimum boat margin from −13.33% to −46.25%. The
selected path forms the angles and evaluates sine and cosine in FP64,
then stores the phases in FP32. That is the `db53342` rotary path.

The timestep change alone explains much of the pear trajectory
sensitivity. Its fixed-input stage-zero cosine improved from
`1.18137e-4` to `7.17913e-5`, yet the free trajectory picked up 29
pear misses. Modulation widening alone removed four boat misses
without increasing the two surviving excesses. Batched affine alone
cleared boat and introduced two pear misses. Combining the widened
single-row and batched maps with the original angle path kept pear
and pitcher inside every bar and reduced the surviving boat excesses
to about 1.46%. This same combination lowered the fixed-input
step-zero cosine for all three cases relative to `db53342`.

The interaction run isolates the pear regression in `fd5446d`.
The two affine groups are the same in that run, up to the
arithmetic-neutral refactor. Restoring the original angle path
reduced pear's Engine-conditioned first-denoiser cosine from
`7.36339e-4` to `1.66172e-4`, and the fixed-input cosine from
`2.36894e-4` to `6.02005e-5`. Those changes occur upstream of
the decoder shift. Early angle rounding was sufficient to increase
boat drift by itself, and it amplified pear drift in the combined
review candidate. The selected candidate retains the two affine
groups together on the strength of the combined G3a result.

### R1 capture provenance and role boundary

The tracked R1 index and G3a BF16 environment both name the MPS device
and record `bfloat16` parameters for the text encoder, transformer and
VAE. Both pin the model revision
`f332072aa78be7aecdf3ee76d5c247082da564a6` and Torch revision
`449b1768410104d3ed79d3bcfe4ba1d65c7f22c0`. Both reports state that
CPU fallback was disabled. The original FP32 transformer was cast
to BF16 in both captures. The R1 input SHA-256
`1dad30e165e318d41e9347e5113e4ee0467fc786e3920ea47c29c5e8c624db7e`
is exactly the G3a BF16 pear Safetensors file.

This matches the documented model and precision configuration. R1
loaded components separately, captured in-component inputs and
outputs, and replayed those blocks in isolation. Its report says the
resulting pear conditioning, denoiser output and raw decoder output
matched G3a byte-for-byte. The fingerprint index does not establish
all kernel dispatch or intermediate rounding choices across the
three-case trajectory. Matching an R1 fingerprint is supporting
evidence. The comparison target for acceptance and change selection
is the full G3a BF16 trajectory. [R1 report](R1-block-reference.md),
[G3a capture report](G3-reference.md).

The implementation session restored the research-owned spec to its
original bytes. ADR 0014 records the decoder-input rule and the status
of the R1 timestep-bias and phase findings. PLAN tracks the research
follow-up.

### FP32 attention kernel-order control

The diagnostic used the same `fd5446d` denoiser and the three original
FP32 transformer shards, with the recorded FP32 frame, caption and
time at step zero. It ran MLX fused scaled-dot-product attention and
explicit FP32 query-key matmul, scaling, softmax and value matmul on
the same Metal device. The explicit path tiled independent query rows
to bound memory without partitioning the keys. All other operations
and inputs were shared. Both outputs were FP32. The fused arm
reproduced the previously reported witness comparisons.

| Case | Metric | Explicit vs fused | Fused vs witness | Explicit vs witness | Fused witness gap / kernel-order difference |
| --- | --- | ---: | ---: | ---: | ---: |
| pear | `max_absolute` | 0.027000636 | 0.028026938 | 0.01737994 | 1.038× |
| pear | `rmse` | 0.0036112317 | 0.004179861 | 0.0018269494 | 1.1575× |
| pear | `cosine_distance` | 2.0255991e-06 | 2.5612112e-06 | 3.7922975e-07 | 1.2644× |
| boat | `max_absolute` | 0.0071731806 | 0.022534832 | 0.029403687 | 3.1415× |
| boat | `rmse` | 0.00085457351 | 0.0018678315 | 0.0020755696 | 2.1857× |
| boat | `cosine_distance` | 1.2669271e-07 | 5.1135469e-07 | 6.9638098e-07 | 4.0362× |
| pitcher | `max_absolute` | 0.041054249 | 0.11311591 | 0.13485646 | 2.7553× |
| pitcher | `rmse` | 0.0023037032 | 0.0063662012 | 0.006953033 | 2.7635× |
| pitcher | `cosine_distance` | 8.5336979e-07 | 6.4334977e-06 | 7.7158877e-06 | 7.5389× |

Pear's fused witness gap is 1.26× the measured kernel-order cosine
difference, and explicit attention decreases the residual. Boat and
pitcher are 4.04× and 7.54× above this control in cosine, with RMSE
ratios of 2.19× and 2.76×. Explicit attention leaves a residual in
both. That is an unexplained structural indication for boat and
pitcher. The control varies one operation family, so it leaves other
kernel or precision differences open. This diagnostic has no frozen
threshold and leaves both gating references and inference kernels
unchanged.

The same diagnostic on the selected candidate using the original rotary
path gave the following values. The kernel comparison holds all
non-attention arithmetic fixed within each run.

| Case | Metric | Explicit vs fused | Fused vs witness | Explicit vs witness | Fused witness gap / kernel-order difference |
| --- | --- | ---: | ---: | ---: | ---: |
| pear | `max_absolute` | 0.018009543 | 0.014053106 | 0.02422142 | 0.78031× |
| pear | `rmse` | 0.0025784359 | 0.0020360776 | 0.0041283737 | 0.78966× |
| pear | `cosine_distance` | 1.0326541e-06 | 5.2851387e-07 | 2.5331588e-06 | 0.5118× |
| boat | `max_absolute` | 0.00679636 | 0.029471159 | 0.031194448 | 4.3363× |
| boat | `rmse` | 0.00071320502 | 0.0023504965 | 0.002413764 | 3.2957× |
| boat | `cosine_distance` | 9.0527951e-08 | 8.9530924e-07 | 9.6243196e-07 | 9.8899× |
| pitcher | `max_absolute` | 0.070553303 | 0.094874024 | 0.13703752 | 1.3447× |
| pitcher | `rmse` | 0.0027226433 | 0.0055340007 | 0.0071589869 | 2.0326× |
| pitcher | `cosine_distance` | 1.1923342e-06 | 4.8421994e-06 | 8.1889905e-06 | 4.0611× |

On the selected candidate, boat's cosine residual is 9.89× the
measured kernel-order difference and pitcher’s is 4.06×. The
corresponding RMSE ratios are 3.30× and 2.03×. These gaps are larger
than this attention-order control and remain unexplained. Pear's
residual is within the scale of the control.

### Reverification and remaining gates

The runs used the reference M5 Pro, 64 GiB, arm64 macOS 27.2.1
(26B131), Rust 1.99.1, Xcode 27.2 (27B52), Metal 32023.922, and
MLX 0.32.2 via mlx-rs 0.34.0. All runs used the offline native
environment with unsandboxed access for the GPU. The final process
recorded a Z-Image peak of 29,564,596,236 bytes in the MLX allocator
(`Z-Image peak MLX bytes` in `build/g6b-bisect/final.log`).

| Tier | Command | Result |
| --- | --- | --- |
| Pure | `cargo fmt --check`, `cargo clippy --locked --workspace --all-targets -- -D warnings`, `cargo test --locked --workspace` | Passed. 35 tests passed and nine opt-ins were ignored. |
| Synthetic GPU | `RESUT_GPU_TESTS=1 cargo test --locked -p resut-flux --test gpu -- --ignored --nocapture` | Passed. |
| Diagnostic GPU | `RESUT_GPU_TESTS=1 cargo test --locked -p resut-z-image --lib -- --ignored --nocapture --test-threads=1` | The FP32 witness and R1 fingerprint diagnostic completed. The checksum comparison does not gate on R1 input or output digests. |
| Model GPU | `RESUT_GPU_TESTS=1 cargo test --locked -p resut-flux -p resut-z-image --test model g3a_reference_acceptance -- --ignored --nocapture` | FLUX matched all 255 previous measurements, including the 0.74% pear image and 3.40% boat text cosine margins. Z-Image passed all exact checks and had two frozen boat misses. |

The replay matched the actual first frame and time bit-for-bit,
and the Engine-caption replay matched its first raw prediction in
each case. All 285 pre-decode trajectory and teacher-forced
measurements reproduced the selected interaction run at logged
precision. The captured final FP32 scheduler sample also produced
the exact BF16 decoder input for each case. The final denoiser
remained non-gating because its Euler multiplier is zero.

| Case | Stage | Metric | Measured | Frozen bound | Above bound |
| --- | --- | --- | ---: | ---: | ---: |
| boat | `denoiser_00` | `max_absolute` | 0.2734375 | 0.2695041895 | 1.46% |
| boat | `scheduler_00` | `max_absolute` | 0.01242899895 | 0.01225024462 | 1.46% |

The frozen schema 4 file retains SHA-256
`a3845c574b124396498e89dc1b060bf6a72556f45299ac13645939a8f35024b2`.

### Borderline passes

| Case | Stage | Metric | Measured | Frozen bound | Headroom |
| --- | --- | --- | ---: | ---: | ---: |
| pitcher | `text_encoder` | `p99_channel_relative_l2` | 0.04470078276 | 0.04633310388 | 3.52% |

### Non-gating final denoiser

Each cell gives the measured quantity followed by its per-case
diagnostic bound.

| Case | Max absolute | RMSE | Cosine distance | Max channel-relative L₂ | P99 channel-relative L₂ |
| --- | ---: | ---: | ---: | ---: | ---: |
| pear | 4.9765625 / 5.979847312 | 0.5465657152 / 0.6926920066 | 0.07574898161 / 0.09778953753 | 0.7341217645 / 0.9638770133 | 0.7228774599 / 0.947451798 |
| boat | 4.28515625 / 5.406260192 | 0.3690725554 / 0.4991444554 | 0.04123576015 / 0.06030302243 | 0.523425053 / 0.7166883607 | 0.5160551912 / 0.705104091 |
| pitcher | 7.03125 / 8.852755129 | 0.6110612652 / 0.7741645453 | 0.1110948034 / 0.142806325 | 0.7891225144 / 0.9914110733 | 0.7669152194 / 0.9631518383 |

### Revised teacher-forced proposals

The 150 measurements use captured BF16 inputs, including the
final denoiser. The left number is the maximum across the
three cases and the right number is 1.25 times that maximum. The
user froze these proposals in schema 5.

| Stage | Max absolute | RMSE | Cosine distance | Max channel-relative L₂ | P99 channel-relative L₂ |
| --- | ---: | ---: | ---: | ---: | ---: |
| `text_encoder` | 8 / 10 | 0.1604529439 / 0.2005661799 | 4.338677027e-06 / 5.423346284e-06 | 0.05831677487 / 0.07289596859 | 0.04470078276 / 0.05587597845 |
| `denoiser_00` | 1.029296875 / 1.286621094 | 0.03736115528 / 0.0467014441 | 0.0002256364411 / 0.0002820455514 | 0.02612568631 / 0.03265710789 | 0.02600228371 / 0.03250285464 |
| `scheduler_00` | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| `denoiser_04` | 1.3671875 / 1.708984375 | 0.01690835669 / 0.02113544586 | 7.142403978e-05 / 8.928004972e-05 | 0.01963115291 / 0.02453894114 | 0.01920266363 / 0.02400332954 |
| `scheduler_04` | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| `denoiser_07` | 0.28515625 / 0.3564453125 | 0.01129414414 / 0.01411768018 | 3.371991958e-05 / 4.214989947e-05 | 0.01267634599 / 0.01584543248 | 0.01266316381 / 0.01582895476 |
| `scheduler_07` | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| `denoiser_08` | 0.5625 / 0.703125 | 0.01872673857 / 0.02340842322 | 0.0001057974303 / 0.0001322467879 | 0.02567371584 / 0.0320921448 | 0.02547620416 / 0.0318452552 |
| `scheduler_08` | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| `vae_decode` | 0.166015625 / 0.2075195312 | 0.003540747757 / 0.004425934697 | 1.899139362e-05 / 2.373924203e-05 | 0.006708896686 / 0.008386120858 | 0.006694726506 / 0.008368408132 |

Local experiment inputs are the `variants/` source overlays under
`build/g6b-bisect/`. `run.sh` applies each overlay to a source archive
of `db53342` and runs the same model acceptance harness. The FP32
probe is `fp32-tree/crates/z-image/src/kernel_review.rs` with
`prepare-fp32.rb` selecting the denoiser revision. The corresponding
kernel logs are `fp32-kernels.log` and `fp32-kernels-final.log`.
`final.log` contains all final trajectory and teacher-forced data.

## G6b review follow-up

Historical candidate `fd5446df61ff790d509284943a43d9b9cbfd017a`, before the [bisect](#g6b-bisect-and-final-verification), addressed Claude's B1 and B2 findings on
`db53342` and `0177c44`. G6b is **needs-user**. The corrected pipeline passed all exact checks and 104 of
150 frozen trajectory metrics. There were 40 misses for pear and six
for boat. Pitcher and all 255 FLUX checks passed.
The frozen schema 4 file retains SHA-256
`a3845c574b124396498e89dc1b060bf6a72556f45299ac13645939a8f35024b2`.

### B1 — Decoder latent shift

On captured `scheduler_08` samples, the old FP32 shift produced
601, 670 and 9,997 different BF16 words for pear, boat and pitcher.
With the input rounded to BF16, the divisor remains FP32 and the
quotient rounds to BF16. Rounding the addend `0.1159` to BF16 before
the addition yields zero differing words for all three cases. The
model test now feeds each captured final sample through the production
decoder-input transform and checks the raw words against `vae_input`.

### B2a — First denoiser inputs and pitcher

The acceptance observer receives the actual first frame and time.
Both are bit-identical to the teacher-forced inputs for every case.
Captured conditioning is bit-identical to its own recorded encoder
output. Engine conditioning has the same dtype, shape and valid-token
count (23, 24 and 28) with bit-identical tokenizer masks. The two
encoders produce different feature values. Both prediction calls use
identical position and alignment logic for the same frame and caption
length. All caption spans align to 32 slots, each with a learned
placeholder for each added token, and every slot is eligible for
attention. The image grids contain 256, 320 and 4,096 patches.

Replaying the exact recorded frame and time with the Engine caption
reproduces the actual trajectory prediction bit-for-bit. This leaves
the caption values as the only input perturbation in the first
denoiser comparison. The effect can increase or decrease error
relative to the captured output.

The original candidate reproduced the pitcher inversion using the same
recorded frame and time twice, changing only the caption. Let `e` be
the teacher-forced prediction minus the BF16 target and `d` the
prediction change from substituting the Engine caption. Then
`‖e + d‖² = ‖e‖² + ‖d‖² + 2e·d`. The three terms were
3,148.181, 1,321.291 and −2,719.609. The negative cross term more than
offset the perturbation's own energy. RMSE dropped from 0.1095872 to
0.0817019 and cosine distance from 0.00193695 to 0.00107679.
For the corrected candidate the three squared-error terms were
220.322, 4386.7 and 19.0187. The recorded trajectory,
teacher-forced prediction and caption-only replay use the same
boundary layouts. The caption comparison counted 50,782, 53,329 and
62844
different BF16 words for pear, boat and pitcher, respectively.
The corrected fixed-input denoiser step-zero cosine distances were
`2.36894e-4`, `2.49046e-5` and `1.36012e-4`, respectively,
compared with `1.18137e-4`, `1.08081e-4` and `1.93695e-3`
before the fixes. With Engine conditioning the corrected distances
were `7.36339e-4`, `1.21897e-4` and `2.86085e-3`.

### B2b — Denoiser precision audit

| Boundary | Ordering and evidence |
| --- | --- |
| Frame and padding | Patch rows, columns and channels are packed in R1 order. Learned padding follows projection and stays eligible. The first image and caption refiner inputs matched their R1 BF16 digests on pear after the affine correction. |
| Time and projection | The time features are FP32 cosine followed by sine, cast to BF16 before the MLP. A host calculation tested each combination of rounding the two products before or after their biases. Only adding both biases before BF16 rounding reproduced the captured time-vector digest. Stock BF16 single-row MLX has the extra rounding. The Engine explicitly widens the operands for single-row biased maps and rounds the result once. Batched maps use MLX addmm. The time vector matches the first image-refiner and joint-block digests. |
| Modulation and gates | Each affine conditions the four scale and gate groups in specified order. `1+s` and multiplication round in BF16. Tanh evaluates in FP32, then the gate is cast back before multiplication. The final modulation projects `SiLU(e)`. No additional activation precedes the block conditioning map. |
| RMS and Q/K norms | All Z-Image feature and Q/K RMS norms use ε = 10⁻⁵. The stock RMS reduction uses FP32 internally. The normalized value rounds to the input dtype before the learned gain multiplication. The caption input digest checks this order through the first projection. |
| Rotary | FP64 frequency and coordinate products are rounded to FP32 angles before phase construction. Both refiners and the joint stream match their R1 phase and all-valid mask digests. Pair rotation computes in FP32 and restores the head dtype. |
| Attention | Q, K and V are bias-free in 30 heads of width 128. The scale is `1/sqrt(128)`, with every key eligible for the single image. The stock MLX scaled-dot-product attention kernel uses FP32 softmax and returns in the head dtype. Captures expose neither post-softmax probabilities nor the reference kernel's internal accumulator. |
| MLP and residuals | The bias-free SwiGLU internally widens SiLU to FP32, rounds it to BF16 before multiplication, then projects to model width. Both post-branch learned RMS gains precede BF16 gating and residual addition. The residual is rounded at each branch addition. |
| Final output | Affine-free LayerNorm with ε = 10⁻⁶ is followed by the BF16 scale and a biased patch projection. Cropping drops aligned image placeholders. Unpacking inverts the 2 × 2 layout. The scheduler alone widens and negates the raw prediction. |

Both first-refiner output digests still differ even with bit-exact
inputs. The local R1 index has their output hashes and shapes. Full
intermediate tensors are unavailable in this checkout. A bounded
probe tested gain multiplication before or after rounding for feature
and head RMS and compared stock attention with explicit FP32 attention
and BF16 logits. None of the 24 refiner output digests matched.
With the candidate's RMS ordering, the explicit FP32 and stock
attention differed by at most 0.05865 RMSE in these
two attention outputs. This checks the fused path against an explicit
softmax computation with the same Q, K and V. Against an independent
FP64 host calculation on 1,536 values per refiner, fused and explicit
RMSE were 0.09029 and 0.09163 for image (output RMS 53.81), and 0.01523
and 0.01533 for caption (output RMS 8.74). The reference difference
within the first refiner block remains unresolved.

### B2c — Original FP32 transformer

The same Engine denoiser ran with the original FP32 transformer shards
from the verified G6a store and G3a FP32 frame, caption and time.
Weights, activations and output were FP32, with the specified FP64
rotary angle construction. The prior ordering
was measured on all four recorded denoiser checkpoints. The corrected
ordering was replayed on step zero for all three cases.

| Case | FP32 step-zero max absolute | RMSE | Cosine distance |
| --- | ---: | ---: | ---: |
| pear | 2.80269384384155e-2 | 4.17986099984800e-3 | 2.56121123776154e-6 |
| boat | 2.25348323583603e-2 | 1.86783148394097e-3 | 5.11354687593446e-7 |
| pitcher | 1.13115906715393e-1 | 6.36620120756526e-3 | 6.43349767948109e-6 |

FP32 errors persist at smaller scale than BF16. The replay, exact R1
boundaries and bounded block probe establish the checked layout and
precision corrections. The residual FP32 difference does not identify
a structural or arithmetic departure at a particular operation.

### Reverification and frozen bars

The reference host was the unsandboxed M5 Pro, 64 GiB, arm64 macOS
27.2.1 (26B131), Rust 1.99.1, Xcode 27.2, Metal 32023.922, and
MLX 0.32.2 via mlx-rs 0.34.0. All runs used the offline native
environment.

| Tier | Command | Result |
| --- | --- | --- |
| Pure | `cargo fmt --check`, `cargo clippy --locked --workspace --all-targets -- -D warnings`, `cargo test --locked --workspace` | Passed. 35 tests passed and nine opt-ins were ignored. Includes domain purity and the exact R1 angle regression. |
| Synthetic GPU | `RESUT_GPU_TESTS=1 cargo test --locked -p resut-flux --test gpu -- --ignored --nocapture` | Passed. |
| Diagnostic GPU | `RESUT_GPU_TESTS=1 cargo test --locked -p resut-z-image --lib TEST -- --ignored --nocapture` for `r1_denoiser_embedded_inputs` and `fp32_denoiser_witness` | Both passed. BF16 R1 embedded inputs matched exactly and the FP32 stage-zero witness ran for every case. |
| Model GPU | `RESUT_GPU_TESTS=1 cargo test --locked -p resut-flux -p resut-z-image --test model g3a_reference_acceptance -- --ignored --nocapture` | FLUX reproduced all 255 checks, including the 0.74% pear image and 3.40% boat text cosine margins. Z-Image failed frozen trajectory bars as shown below. |

The combined run kept `denoiser_08` diagnostic with zero Euler
multiplier. The FP32 witness noise matched the BF16 noise
for all three cases. With recorded sample and velocity, all
teacher-forced scheduler metrics again measured zero. Visual inspection
showed the green pear on a pale plate, the red paper boat with its
reflection, and the blue pitcher with three lemons. Peak MLX allocator
usage for the Z-Image acceptance process was 29,564,596,236 bytes.

### Frozen limits exceeded

| Case | Stage | Metric | Measured | Frozen bound | Above bound |
| --- | --- | --- | ---: | ---: | ---: |
| pear | `denoiser_00` | `max_absolute` | 0.5029296875 | 0.4212591052 | 19.39% |
| pear | `denoiser_00` | `rmse` | 0.06880831772 | 0.0461931318 | 48.96% |
| pear | `denoiser_00` | `cosine_distance` | 0.0007363387072 | 0.0002643514849 | 178.55% |
| pear | `denoiser_00` | `max_channel_relative_l2` | 0.05744442475 | 0.03422639131 | 67.84% |
| pear | `denoiser_00` | `p99_channel_relative_l2` | 0.05668731725 | 0.03408565184 | 66.31% |
| pear | `scheduler_00` | `max_absolute` | 0.02286045253 | 0.01914814115 | 19.39% |
| pear | `scheduler_00` | `rmse` | 0.00312765203 | 0.002099688588 | 48.96% |
| pear | `scheduler_00` | `cosine_distance` | 5.384299283e-06 | 1.933925903e-06 | 178.41% |
| pear | `scheduler_00` | `max_channel_relative_l2` | 0.005915504682 | 0.003894649636 | 51.89% |
| pear | `scheduler_00` | `p99_channel_relative_l2` | 0.005869566781 | 0.003845568605 | 52.63% |
| pear | `denoiser_04` | `rmse` | 0.2757215646 | 0.2330442145 | 18.31% |
| pear | `denoiser_04` | `cosine_distance` | 0.01720837669 | 0.009778537981 | 75.98% |
| pear | `denoiser_04` | `max_channel_relative_l2` | 0.2674485808 | 0.2410873522 | 10.93% |
| pear | `denoiser_04` | `p99_channel_relative_l2` | 0.2645801124 | 0.2404983218 | 10.01% |
| pear | `scheduler_04` | `rmse` | 0.07314633616 | 0.05164617276 | 41.63% |
| pear | `scheduler_04` | `cosine_distance` | 0.004086767486 | 0.001625110427 | 151.48% |
| pear | `scheduler_04` | `max_channel_relative_l2` | 0.1150222909 | 0.07845065502 | 46.62% |
| pear | `scheduler_04` | `p99_channel_relative_l2` | 0.1148955409 | 0.07781546261 | 47.65% |
| pear | `denoiser_07` | `rmse` | 0.3533865761 | 0.3182321956 | 11.05% |
| pear | `denoiser_07` | `cosine_distance` | 0.02908344323 | 0.01876300574 | 55.00% |
| pear | `denoiser_07` | `max_channel_relative_l2` | 0.3882433117 | 0.3827797012 | 1.43% |
| pear | `denoiser_07` | `p99_channel_relative_l2` | 0.3824727969 | 0.376816702 | 1.50% |
| pear | `scheduler_07` | `max_absolute` | 2.293684602 | 2.242214978 | 2.30% |
| pear | `scheduler_07` | `rmse` | 0.2520666576 | 0.2000088239 | 26.03% |
| pear | `scheduler_07` | `cosine_distance` | 0.01985493124 | 0.009924647417 | 100.06% |
| pear | `scheduler_07` | `max_channel_relative_l2` | 0.4275190657 | 0.3991900589 | 7.10% |
| pear | `scheduler_07` | `p99_channel_relative_l2` | 0.4156621319 | 0.3840946659 | 8.22% |
| pear | `scheduler_08` | `max_absolute` | 2.293684602 | 2.242214978 | 2.30% |
| pear | `scheduler_08` | `rmse` | 0.2520666576 | 0.2000088239 | 26.03% |
| pear | `scheduler_08` | `cosine_distance` | 0.01985493124 | 0.009924647417 | 100.06% |
| pear | `scheduler_08` | `max_channel_relative_l2` | 0.4275190657 | 0.3991900589 | 7.10% |
| pear | `scheduler_08` | `p99_channel_relative_l2` | 0.4156621319 | 0.3840946659 | 8.22% |
| pear | `vae_decode` | `rmse` | 0.1120581835 | 0.07019167548 | 59.65% |
| pear | `vae_decode` | `cosine_distance` | 0.01282603638 | 0.003995778537 | 220.99% |
| pear | `vae_decode` | `max_channel_relative_l2` | 0.1819270203 | 0.1150816605 | 58.09% |
| pear | `vae_decode` | `p99_channel_relative_l2` | 0.1812769487 | 0.1146662083 | 58.09% |
| pear | `final_image` | `rmse` | 0.05603944788 | 0.03512570526 | 59.54% |
| pear | `final_image` | `cosine_distance` | 0.00252713549 | 0.0007923087807 | 218.96% |
| pear | `final_image` | `max_channel_relative_l2` | 0.08924138825 | 0.05608808758 | 59.11% |
| pear | `final_image` | `p99_channel_relative_l2` | 0.08872862838 | 0.05576697159 | 59.11% |
| boat | `denoiser_00` | `max_absolute` | 0.3984375 | 0.2695041895 | 47.84% |
| boat | `denoiser_00` | `cosine_distance` | 0.0001218965348 | 9.805869124e-05 | 24.31% |
| boat | `scheduler_00` | `max_absolute` | 0.01811087132 | 0.01225024462 | 47.84% |
| boat | `scheduler_00` | `cosine_distance` | 7.872355928e-07 | 6.459994575e-07 | 21.86% |
| boat | `scheduler_00` | `max_channel_relative_l2` | 0.002092987667 | 0.001757768535 | 19.07% |
| boat | `scheduler_00` | `p99_channel_relative_l2` | 0.002052138203 | 0.001744928871 | 17.61% |

### Borderline passes

| Case | Stage | Metric | Measured | Frozen bound | Headroom |
| --- | --- | --- | ---: | ---: | ---: |
| boat | `denoiser_00` | `rmse` | 0.02621124337 | 0.02666678644 | 1.71% |
| boat | `denoiser_00` | `max_channel_relative_l2` | 0.02014058887 | 0.02045966728 | 1.56% |
| boat | `denoiser_00` | `p99_channel_relative_l2` | 0.01993784045 | 0.02023904041 | 1.49% |
| boat | `scheduler_00` | `rmse` | 0.001191420714 | 0.001212127115 | 1.71% |
| boat | `scheduler_04` | `max_absolute` | 0.2747298479 | 0.2827001363 | 2.82% |
| boat | `denoiser_07` | `max_absolute` | 2.359375 | 2.409407794 | 2.08% |
| pitcher | `text_encoder` | `p99_channel_relative_l2` | 0.04470078276 | 0.04633310388 | 3.52% |

### Non-gating final denoiser

Each cell gives the measured quantity followed by its per-case
diagnostic bound.

| Case | Max absolute | RMSE | Cosine distance | Max channel-relative L₂ | P99 channel-relative L₂ |
| --- | ---: | ---: | ---: | ---: | ---: |
| pear | 4.765625 / 5.979847312 | 0.6582034276 / 0.6926920066 | 0.1110738199 / 0.09778953753 | 0.9066051401 / 0.9638770133 | 0.8897430928 / 0.947451798 |
| boat | 5.28125 / 5.406260192 | 0.4280863987 / 0.4991444554 | 0.05544463113 / 0.06030302243 | 0.6013952961 / 0.7166883607 | 0.5967064207 / 0.705104091 |
| pitcher | 7.203125 / 8.852755129 | 0.6202175577 / 0.7741645453 | 0.1147108777 / 0.142806325 | 0.7936589926 / 0.9914110733 | 0.7720615576 / 0.9631518383 |

### Revised teacher-forced proposals

The 150 measurements use captured BF16 inputs, including the
non-gating final denoiser. The left number is the maximum across the
three cases and the right number is 1.25 times that maximum. The
proposal is pending user decision.

| Stage | Max absolute | RMSE | Cosine distance | Max channel-relative L₂ | P99 channel-relative L₂ |
| --- | ---: | ---: | ---: | ---: | ---: |
| `text_encoder` | 8 / 10 | 0.1604529439 / 0.2005661799 | 4.338677027e-06 / 5.423346284e-06 | 0.05831677487 / 0.07289596859 | 0.04470078276 / 0.05587597845 |
| `denoiser_00` | 0.798828125 / 0.9985351562 | 0.0390598129 / 0.04882476612 | 0.000236894028 / 0.000296117535 | 0.02798073696 / 0.0349759212 | 0.02767536956 / 0.03459421195 |
| `scheduler_00` | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| `denoiser_04` | 1.3203125 / 1.650390625 | 0.01703625319 / 0.02129531649 | 7.250908569e-05 / 9.063635712e-05 | 0.01751245572 / 0.02189056965 | 0.01737091772 / 0.02171364716 |
| `scheduler_04` | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| `denoiser_07` | 0.18359375 / 0.2294921875 | 0.01105757246 / 0.01382196557 | 3.232023119e-05 / 4.040028899e-05 | 0.01223039921 / 0.01528799901 | 0.01218156941 / 0.01522696177 |
| `scheduler_07` | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| `denoiser_08` | 0.671875 / 0.83984375 | 0.01929443894 / 0.02411804868 | 0.0001054904166 / 0.0001318630208 | 0.0260229753 / 0.03252871912 | 0.02571043262 / 0.03213804077 |
| `scheduler_08` | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| `vae_decode` | 0.166015625 / 0.2075195312 | 0.003540747757 / 0.004425934697 | 1.899139362e-05 / 2.373924203e-05 | 0.006708896686 / 0.008386120858 | 0.006694726506 / 0.008368408132 |

Per-stage comparisons and the peak MLX allocation are in
`build/g6b-review-combined.log`. Additional receipts are
`build/g6b-review-original-pitcher.log`,
`build/g6b-review-host-aligned.log`, `build/g6b-review-r1-final.log`,
`build/g6b-review-block-probe.log`, and the diagnostic FP32 logs
`build/g6b-review-fp32.log` and `build/g6b-review-fp32-final.log`.
These runs cover realized noise and three guidance-zero cases at
nine evaluations.

## G6b — Z-Image-Turbo BF16

Initial candidate `db5334299b94c5a0486c378f24d7c2fbd1a53270`,
before the [review follow-up](#g6b-review-follow-up). Six of 150 gating Z-Image trajectory metrics exceeded
their frozen limits, all in boat at `denoiser_00` and `scheduler_00`.
Pear and pitcher passed every trajectory gate. All three cases passed
the exact gates for token IDs, boolean masks, realized noise, timesteps
and sigmas. The comparison target was the BF16-cast G3a capture.
The FP32 witness was hash-verified and used to confirm shared noise.
The [schema 4 tolerance file](tolerances.toml) retained SHA-256
`a3845c574b124396498e89dc1b060bf6a72556f45299ac13645939a8f35024b2`.

### Build and tiers

The run used the reference Mac17,16, an Apple M5 Pro with 64 GiB
unified memory, arm64 macOS 27.2.1 (26B131), Rust 1.99.1, Xcode 27.2
(27B52), Metal 32023.922, `mlx-rs 0.34.0` and native MLX 0.32.2.
The session ran unsandboxed for Metal using `. ./tools/native/env.sh`
with the existing offline inputs. The G6a and G5a stores and the G3a
tensor handoff were read-only.

| Tier | Check | Result |
| --- | --- | --- |
| Pure | `cargo fmt --check` and `cargo clippy --locked --workspace --all-targets -- -D warnings` | Passed. |
| Pure | `cargo test --locked --workspace` | 34 passed, seven ignored. Includes domain purity and exact Z-Image schedule and noise tests. |
| Synthetic GPU | `RESUT_GPU_TESTS=1 cargo test --locked -p resut-flux --test gpu -- --ignored --nocapture` | Passed the Metal BF16 tensor and Euler test. |
| Model GPU | `RESUT_GPU_TESTS=1 cargo test --locked -p resut-flux -p resut-z-image --test model g3a_reference_acceptance -- --ignored --nocapture` | Both suites ran. FLUX passed 135 trajectory and 120 teacher-forced metrics. Z-Image reported the six frozen-bar misses. |

The two FLUX replays matched on all 255 logged measurements. FLUX
reproduced its G5b borderline passes, with 0.74% headroom for
pear final-image cosine distance (`7.2292849574e-4 / 7.2832944684e-4`)
and 3.40% for boat text cosine distance
(`7.6323717846e-5 / 7.9011725679e-5`). Z-Image pitcher text p99
channel-relative L₂ was the only Z-Image borderline pass
(`4.4700782761e-2 / 4.6333103880e-2`, 3.52% headroom).

### Effective precision (MOD-004)

| Component | Stage storage and arithmetic |
| --- | --- |
| Tokenizer and geometry | CPU integer IDs and coordinates, with a boolean per-token mask and a causal, key-validity Qwen mask. |
| Text encoder | BF16 weights and block-34 features. FP32 RMS reduction, BF16 normalized values before gains. FP32 rotary phases with BF16 sine and cosine at rotation. |
| Denoiser | FP32 checkpoint coefficients rounded to BF16 by G6a. BF16 input frame, caption features, time MLP and raw prediction. FP32 sinusoidal time features, SiLU and tanh with BF16 outputs. FP64 rotary angle tables with FP32 cosine, sine and pair products, then BF16 heads. Feature and head RMS use FP32 reductions and BF16 normalization outputs. |
| Euler scheduler | FP32 noise, sample, timestep, sigma, signed velocity and update. The raw BF16 output is widened and negated after the frame axis is removed. |
| VAE | BF16 weights, normalized latent and raw RGB. FP32 normalization and SiLU internals with BF16 outputs. At the latent boundary the candidate rounds the initial cast and each scalar operation to BF16, using FP32 scalar constants. |
| Image | FP32 NHWC RGB, scaled and clamped to [0,1]. |

Stock MLX kernels supply internal Metal accumulators. The test
checked stage shapes and dtypes and observed finite, nonconstant
normalized images at all three fixture sizes. Visual comparison with
the BF16 references showed the green pear and pale plate, red paper boat
with reflection, and blue pitcher with three lemons and window light.

### Frozen trajectory misses and localization

| Boat stage | Metric | Measured | Frozen bound | Above bound |
| --- | --- | ---: | ---: | ---: |
| `denoiser_00` | Maximum absolute error | 0.2890625 | 0.2695041895 | 7.26% |
| `denoiser_00` | Cosine distance | 1.1113342000e-4 | 9.8058691242e-5 | 13.33% |
| `scheduler_00` | Maximum absolute error | 0.0131392479 | 0.0122502446 | 7.26% |
| `scheduler_00` | Cosine distance | 7.2841555010e-7 | 6.4599945754e-7 | 12.76% |
| `scheduler_00` | Maximum channel-relative L₂ | 0.0018326971 | 0.0017577685 | 4.26% |
| `scheduler_00` | P99 channel-relative L₂ | 0.0018131765 | 0.0017449289 | 3.91% |

All five boat text metrics passed. Against recorded BF16 conditioning,
frame and time, the boat denoiser still differed from its recorded output
by 0.2734375 maximum absolute error, 0.0247872383 RMSE, and
1.0808142972e-4 cosine distance. Using Engine conditioning increased
those values to 0.2890625, 0.0252542545 and 1.1113342000e-4. With the
recorded scheduler sample and signed velocity, the first update was
exact. The recorded noise-to-frame BF16 cast, denoiser time, prediction
negation, and final zero-delta update were verified at their captured
boundaries. Feeding the teacher-forced prediction into the Euler
step with the recorded sample still produced max absolute error
`1.2428998947e-2`, cosine distance `7.0430180010e-7`, and max/p99
channel-relative L₂ of `1.8480579742e-3` / `1.8146423960e-3`.
Those four measurements exceed the corresponding trajectory bounds.

The implementation follows the R1 order for 2 × 2 patches (row, column,
channel), caption and image alignment, image-first joint attention, and
BF16 projections with FP32 pair rotation. The first denoiser mismatch
persists on the recorded inputs. The investigation did not isolate an
individual Metal kernel or operation as its cause.

A separate host-side BF16 rounding check on the captured final scheduler
samples found a decoder input precision difference. Adding the FP32 shift
used by the candidate differs in 601/16,384 pear, 670/20,480 boat and
9,997/262,144 pitcher values. Rounding the shift constant to BF16 before
addition reproduces every captured decoder input word with the same
division and intermediate rounding. This boundary comes after the
failing stages. All raw decode and final image bars passed. The
investigation left pipeline math and frozen thresholds unchanged.

### Trajectory headroom by stage

Each cell gives the smallest remaining margin across that stage's five
metrics. Negative margins exceeded the frozen bar.

| Stage | Pear | Boat | Pitcher |
| --- | ---: | ---: | ---: |
| `text_encoder` | +13.43% | +10.07% | +3.52% |
| `denoiser_00` | +25.82% | -13.33% | +43.84% |
| `scheduler_00` | +25.82% | -12.76% | +43.84% |
| `denoiser_04` | +24.21% | +37.50% | +55.04% |
| `scheduler_04` | +18.92% | +36.51% | +65.16% |
| `denoiser_07` | +19.82% | +21.86% | +56.22% |
| `scheduler_07` | +19.87% | +28.63% | +54.84% |
| `scheduler_08` | +19.87% | +28.63% | +54.84% |
| `vae_decode` | +12.33% | +35.95% | +21.59% |
| `final_image` | +11.18% | +35.95% | +21.59% |

### Non-gating final denoiser

All five metrics were measured per case. The stage has zero sigma
delta in the following Euler update. Each row gives the measured
quantity followed by its per-case recorded diagnostic bound.

| Case | Max absolute | RMSE | Cosine distance | Max channel-relative L₂ | P99 channel-relative L₂ |
| --- | ---: | ---: | ---: | ---: | ---: |
| pear | 5.4453125 / 5.979847312 | 0.5686499981 / 0.6926920066 | 0.08065105707 / 0.09778953753 | 0.7742972725 / 0.9638770133 | 0.7632206545 / 0.947451798 |
| boat | 4.14453125 / 5.406260192 | 0.3950200321 / 0.4991444554 | 0.04708728572 / 0.06030302243 | 0.5947347252 / 0.7166883607 | 0.5801867711 / 0.705104091 |
| pitcher | 3.640625 / 8.852755129 | 0.3512811609 / 0.7741645453 | 0.03703473369 / 0.142806325 | 0.5422454734 / 0.9914110733 | 0.5291091853 / 0.9631518383 |

### Teacher-forced proposals

All 150 metrics were measured using the inputs in the G3a fixture,
including the non-gating `denoiser_08`. Every scheduler metric measured
exactly zero across the three cases. Each cell below gives the largest
distance across pear, boat and pitcher, then the proposed bound
(1.25 × that distance). These proposals await the user's freeze.

| Stage | Max absolute | RMSE | Cosine distance | Max channel-relative L₂ | P99 channel-relative L₂ |
| --- | ---: | ---: | ---: | ---: | ---: |
| `text_encoder` | 8 / 10 | 0.1604529439 / 0.2005661799 | 4.338677027e-06 / 5.423346284e-06 | 0.05831677487 / 0.07289596859 | 0.04470078276 / 0.05587597845 |
| `denoiser_00` | 2.1796875 / 2.724609375 | 0.1095872057 / 0.1369840072 | 0.001936952373 / 0.002421190467 | 0.08007665999 / 0.100095825 | 0.08005321053 / 0.1000665132 |
| `scheduler_00` | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| `denoiser_04` | 1.4296875 / 1.787109375 | 0.01863423044 / 0.02329278805 | 8.673975495e-05 / 0.0001084246937 | 0.02123947885 / 0.02654934857 | 0.02069855242 / 0.02587319053 |
| `scheduler_04` | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| `denoiser_07` | 0.4765625 / 0.595703125 | 0.0125974479 / 0.01574680987 | 4.195246886e-05 / 5.244058607e-05 | 0.01377190931 / 0.01721488664 | 0.01375702066 / 0.01719627582 |
| `scheduler_07` | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| `denoiser_08` | 0.609375 / 0.76171875 | 0.0266339819 / 0.03329247737 | 0.0002080908539 / 0.0002601135674 | 0.03554308954 / 0.04442886193 | 0.03529129656 / 0.0441141207 |
| `scheduler_08` | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| `vae_decode` | 0.166015625 / 0.2075195312 | 0.003540747757 / 0.004425934697 | 1.899139362e-05 / 2.373924203e-05 | 0.006708896686 / 0.008386120858 | 0.006694726506 / 0.008368408132 |

The combined run reproduced all 315 logged Z-Image measurements from
the standalone run and reached a 29,565,120,528-byte peak in the MLX
allocator. The combined log with all per-case trajectory, diagnostic and
teacher-forced metrics is `build/g6b-combined.log`. The host-side
ordering check is recorded in `build/g6b-ordering.log`. This verification
covers the three pinned guidance-zero cases using realized noise and nine
evaluations. Serving, admission and seeded noise generation are outside
the milestone.

## G5b — FLUX.2 Klein 4B BF16

Candidate `da50b9894c285a3a5f43274e6725ce5f7ac8f101`.
All **135 trajectory checks** and **120 teacher-forced checks** passed for
pear, boat and pitcher. All trajectory measurements reproduced at logged
precision. The two borderline passes were pear final RGB cosine
distance (0.74% headroom) and boat text encoder cosine distance
(3.40% headroom). No teacher-forced checks were borderline.

On 2026-12-06, the user approved changing the pear raw VAE cosine
distance bound from 0.004704911586340815 to 0.0061, rounded from 1.25
times the measured 0.0049132967742. The bounded investigation found no
documented precision departure and saw drift accumulate from text
conditioning through denoising. The pear raw VAE measurement has 19.45%
headroom under the amended bound. The user also froze the proposed
FLUX teacher-forced limits and made them gating for every case.
The [frozen file](tolerances.toml) is schema 4 and its SHA-256 is
`a3845c574b124396498e89dc1b060bf6a72556f45299ac13645939a8f35024b2`.

### Build and tiers

The run used the reference Apple M5 Pro Mac with 64 GiB, arm64 macOS
27.2.1 (26B131), Rust 1.99.1, Xcode 27.2 (27B52) and Metal 32023.922.
The production dependency used mlx-rs 0.34.0, mlx-sys 0.7.0, MLX C
`a341b4925024b88b2c593468f16e12f5e17315da` and MLX 0.32.2
`1f8e74e3f12f31365464a6867c6579f0e9b29d85`.

The CMake build ran with `tools/metal` prepended to PATH (ADR 0005)
and used the retained G1 native sources already under `build/`. The
verbose build log shows SDK-qualified Metal compile calls and linking
of the 183,870,464-byte `build/g5b-metallib/mlx.metallib`.
Its SHA-256 was
`d523d6022efced2817e305fdca37c325868f670d96487aaf24a6864bcda3c722`.
The model weights came from the verified G5a store, opened read-only.
[Build decision](../adr/0010-flux-bf16-pipeline.md).

| Tier | Check | Result |
| --- | --- | --- |
| Pure | `cargo fmt --check` | Passed |
| Pure | `cargo clippy --workspace --all-targets -- -D warnings` | Passed |
| Pure | `cargo test --workspace` | 26 passed, four ignored. Includes domain purity and per-channel metric math. |
| GPU | `RESUT_GPU_TESTS=1 cargo test -p resut-flux --test gpu -- --ignored --nocapture` | Passed synthetic BF16 matmul and Euler update on Metal. |
| Model smoke | `RESUT_GPU_TESTS=1 cargo test -p resut-flux --test model verified_store_smoke -- --ignored --nocapture` | Passed all three tokenizer checks and real-weight pear and boat execution. |
| Model acceptance | `RESUT_GPU_TESTS=1 cargo test -p resut-flux --test model g3a_reference_acceptance -- --ignored --nocapture` | Passed in 28.06 seconds using the documented native setup and schema 4. |

### Exact checks and paired visual comparison

| Case | Token IDs and mask | Positions, timestep/sigma arrays and recorded model times | Serialized noise | Engine compared with BF16 and FP32 references |
| --- | --- | --- | --- | --- |
| Pear, 256 × 256 | Bit-exact | Bit-exact | Bit-exact | All three show the same green pear, white plate and soft side lighting. The plate rim and fine fruit texture vary slightly. |
| Boat, 320 × 256 | Bit-exact | Bit-exact | Bit-exact | The paper boat, red hue, horizon and reflection agree. Small differences appear in the cloud and water texture. |
| Pitcher, 1024 × 1024 | Bit-exact | Bit-exact | Bit-exact | The blue ceramic pitcher, three lemons and sunlit window align. Fine lemon and table details and the window highlights vary. |

All acceptance images had finite, nonconstant RGB in [0,1] at the
requested dimensions. The paired review used full-size pear and boat
images and 512-pixel previews of the 1024-pixel pitcher images. The separate
two-case smoke run reported a peak of
15,212,992,866 bytes from MLX. This is an allocator measurement from
the smoke process. Admission planning belongs to G5c.

The primary G3a manifest matched its approved SHA-256
`7996601d271a67878815cf21d20ccc17ab1d14c7ef2cba6c1d338c466c8b6aba`.
All six input Safetensors files matched the manifest lengths and
SHA-256 hashes, and the BF16 digests also matched the tracked index.
The six PNGs used for comparison matched the manifest hashes.
Each exact BF16 noise sample was shared with the FP32 witness after
promotion. Reference noise is replayed from serialized samples.
Seed-to-noise parity is outside the demonstrated coverage.
Schema 4 run logs are in `build/g5b-frozen-v4/`. Earlier evidence is in
`build/g5b-acceptance.log`,
`build/g5b-visual-hashes.log` and `build/g5b-paired/`.

### Effective precision (MOD-004)

| Component | Observed storage or output | Explicit arithmetic boundaries |
| --- | --- | --- |
| Tokenizer and geometry | Integer IDs, key mask and positions | CPU tokenization and indexing |
| Text encoder | BF16 weights and conditioning | FP32 RMS reduction, BF16 normalized values before gains. FP32 rotary phases cast to BF16 before rotation. |
| Denoiser | BF16 weights, time input and velocity | FP32 sinusoidal features and rotary products. BF16 time MLP input. Stock MLX attention uses FP32 softmax. |
| Euler scheduler | FP32 timestep and sigma arrays. BF16 sample, velocity and returned update. | FP32 delta and multiply, BF16 rounded product, FP32 addition, BF16 rounding at return. |
| VAE | BF16 weights, packed latent boundary and raw RGB | FP32 group normalization and activation internals with BF16 outputs. |
| Image | FP32 NHWC RGB | FP32 scaling and clamp to [0,1]. |

The table records the checked shapes and dtypes at the executable
boundaries and the explicit widening in the implementation. Internal
Metal accumulators are selected by the stock MLX kernels.

### Frozen trajectory metrics

Each cell gives the measured distance, the frozen bound and the remaining margin.
The margin is 100 × (1 − distance / bound). A negative value exceeds the bound.
Borderline passes are within 5% of the bound.

| Case | Stage | Max absolute | RMSE | Cosine distance | Max channel-relative L₂ | P99 channel-relative L₂ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| pear | `text_encoder` | 135.7460938 / 169.6826172 (+20.00%) | 0.2020779735 / 0.2642227838 (+23.52%) | 6.227274588e-05 / 8.878214917e-05 (+29.86%) | 0.2190890917 / 0.2975064388 (+26.36%) | 0.1845932556 / 0.2437039534 (+24.26%) |
| pear | `denoiser_00` | 0.4612186551 / 0.5111245811 (+9.76%) | 0.05270511761 / 0.07217144806 (+26.97%) | 0.0005900546043 / 0.00088186167 (+33.09%) | 0.05128751599 / 0.06801565925 (+24.59%) | 0.05112919767 / 0.06282582632 (+18.62%) |
| pear | `scheduler_00` | 0.02103990316 / 0.02385646105 (+11.81%) | 0.002836941585 / 0.003779591933 (+24.94%) | 4.431244915e-06 / 6.29625059e-06 (+29.62%) | 0.00488333921 / 0.005595002839 (+12.72%) | 0.004514585564 / 0.005370513681 (+15.94%) |
| pear | `denoiser_02` | 3.376723766 / 4.396685958 (+23.20%) | 0.1520687551 / 0.1898966431 (+19.92%) | 0.008128605635 / 0.01013332664 (+19.78%) | 0.2172028927 / 0.2797139678 (+22.35%) | 0.1962044724 / 0.2472233196 (+20.64%) |
| pear | `scheduler_02` | 0.5963227004 / 0.7966729067 (+25.15%) | 0.03168239266 / 0.03957941116 (+19.95%) | 0.0008014645866 / 0.001000802929 (+19.92%) | 0.06148087655 / 0.0819414354 (+24.97%) | 0.06006872609 / 0.07634562545 (+21.32%) |
| pear | `denoiser_03` | 3.136538327 / 3.862079158 (+18.79%) | 0.1631474766 / 0.2007416124 (+18.73%) | 0.009342377208 / 0.01132628298 (+17.52%) | 0.2132954046 / 0.2674762537 (+20.26%) | 0.2059210253 / 0.2343755138 (+12.14%) |
| pear | `scheduler_03` | 2.810388446 / 3.522751182 (+20.22%) | 0.139441097 / 0.172140335 (+19.00%) | 0.01147127994 / 0.01401241099 (+18.13%) | 0.2313978668 / 0.2808023719 (+17.59%) | 0.2299276123 / 0.280471767 (+18.02%) |
| pear | `vae_decode` | 0.8181315660 / 1.151761077 (+28.97%) | 0.06086466028 / 0.06608472856 (+7.90%) | 0.004913296774 / 0.0061 (+19.45%) | 0.1087250355 / 0.1233068996 (+11.83%) | 0.1085275066 / 0.1229417643 (+11.72%) |
| pear | `final_image` | 0.409065783 / 0.5758805573 (+28.97%) | 0.03042035796 / 0.0330682619 (+8.01%) | **0.0007229284957 / 0.0007283294468 (+0.74%)** | 0.04742696925 / 0.05384060585 (+11.91%) | 0.04723632085 / 0.05357024169 (+11.82%) |
| boat | `text_encoder` | 135.7460938 / 169.6826172 (+20.00%) | 0.2173837972 / 0.2543834274 (+14.54%) | **7.632371785e-05 / 7.901172568e-05 (+3.40%)** | 0.2313270328 / 0.2730561666 (+15.28%) | 0.198507436 / 0.2313958327 (+14.21%) |
| boat | `denoiser_00` | 0.4494177997 / 0.7705923915 (+41.68%) | 0.04172314918 / 0.05428026379 (+23.13%) | 0.000461418204 / 0.0006122532512 (+24.64%) | 0.04790736364 / 0.07134254296 (+32.85%) | 0.04519526938 / 0.06805869199 (+33.59%) |
| boat | `scheduler_00` | 0.02068507671 / 0.03569951281 (+42.06%) | 0.002442019039 / 0.003138191027 (+22.18%) | 3.207438371e-06 / 4.23401623e-06 (+24.25%) | 0.003610933416 / 0.004406987618 (+18.06%) | 0.003518041086 / 0.004342530252 (+18.99%) |
| boat | `denoiser_02` | 0.8322819471 / 1.681025177 (+50.49%) | 0.05956372908 / 0.09289413485 (+35.88%) | 0.001375395751 / 0.002674250224 (+48.57%) | 0.08108820692 / 0.1327447265 (+38.91%) | 0.07790720634 / 0.1214124789 (+35.83%) |
| boat | `scheduler_02` | 0.1467339992 / 0.4126134887 (+64.44%) | 0.01276230726 / 0.02014925642 (+36.66%) | 0.000126221671 / 0.000251794068 (+49.87%) | 0.02084378124 / 0.03921510505 (+46.85%) | 0.01997136253 / 0.0352788865 (+43.39%) |
| boat | `denoiser_03` | 1.005568385 / 1.692999005 (+40.60%) | 0.07674636645 / 0.1281627106 (+40.12%) | 0.002192979976 / 0.004897890449 (+55.23%) | 0.1109827026 / 0.1990518125 (+44.24%) | 0.108243656 / 0.1851432934 (+41.54%) |
| boat | `scheduler_03` | 0.8329366446 / 1.268876195 (+34.36%) | 0.06012302611 / 0.1012108441 (+40.60%) | 0.002232177342 / 0.005069722909 (+55.97%) | 0.103752358 / 0.1906198846 (+45.57%) | 0.1019145209 / 0.1716873194 (+40.64%) |
| boat | `vae_decode` | 0.4159823209 / 0.8829585463 (+52.89%) | 0.01455237232 / 0.03203646635 (+54.58%) | 0.0005152977206 / 0.001939455476 (+73.43%) | 0.04242168357 / 0.07937348769 (+46.55%) | 0.04217195665 / 0.07924156458 (+46.78%) |
| boat | `final_image` | 0.2079911828 / 0.4420896247 (+52.95%) | 0.007265900574 / 0.01606025237 (+54.76%) | 7.446485842e-05 / 0.0002736350041 (+72.79%) | 0.01350451202 / 0.02881509189 (+53.13%) | 0.0134703971 / 0.02877042389 (+53.18%) |
| pitcher | `text_encoder` | 135.7460938 / 169.6826172 (+20.00%) | 0.2324519168 / 0.2816771762 (+17.48%) | 9.070995976e-05 / 0.0001047093628 (+13.37%) | 0.2551484579 / 0.3712723136 (+31.28%) | 0.2058573122 / 0.2594602107 (+20.66%) |
| pitcher | `denoiser_00` | 1.197065959 / 1.984014064 (+39.66%) | 0.08951612495 / 0.1508115646 (+40.64%) | 0.003329574013 / 0.007570117201 (+56.02%) | 0.1043475774 / 0.2021916789 (+48.39%) | 0.1028198198 / 0.1950422816 (+47.28%) |
| pitcher | `scheduler_00` | 0.03962931037 / 0.06507340819 (+39.10%) | 0.003336254858 / 0.005317938664 (+37.26%) | 5.891293263e-06 / 1.196936268e-05 (+50.78%) | 0.004892035281 / 0.008700922712 (+43.78%) | 0.004817487584 / 0.008340865822 (+42.24%) |
| pitcher | `denoiser_02` | 5.148471117 / 6.407790855 (+19.65%) | 0.2314716197 / 0.409249376 (+43.44%) | 0.02130264671 / 0.05324403715 (+59.99%) | 0.2682013424 / 0.4605657958 (+41.77%) | 0.2560163509 / 0.449880557 (+43.09%) |
| pitcher | `scheduler_02` | 0.8978304863 / 1.162019968 (+22.74%) | 0.03787388669 / 0.06917134899 (+45.25%) | 0.0009804337966 / 0.002615180185 (+62.51%) | 0.06141777264 / 0.1110521038 (+44.69%) | 0.06047026378 / 0.1073595037 (+43.67%) |
| pitcher | `denoiser_03` | 5.1851511 / 6.338485777 (+18.20%) | 0.2793412757 / 0.469036026 (+40.44%) | 0.02949924077 / 0.06654346795 (+55.67%) | 0.3149436475 / 0.4932353966 (+36.15%) | 0.3004150157 / 0.4891248986 (+38.58%) |
| pitcher | `scheduler_03` | 4.551879883 / 5.508841276 (+17.37%) | 0.2397541773 / 0.4144696795 (+42.15%) | 0.03000569216 / 0.07139931462 (+57.97%) | 0.3071347504 / 0.568053251 (+45.93%) | 0.3001643755 / 0.5587388457 (+46.28%) |
| pitcher | `vae_decode` | 1.746804357 / 2.115056217 (+17.41%) | 0.07693615029 / 0.1382029425 (+44.33%) | 0.007008931287 / 0.01817159928 (+61.43%) | 0.1214007567 / 0.241692054 (+49.77%) | 0.1213295465 / 0.2410477219 (+49.67%) |
| pitcher | `final_image` | 0.8734021783 / 1.057528108 (+17.41%) | 0.03846732996 / 0.06910694809 (+44.34%) | 0.001771827096 / 0.004594385888 (+61.43%) | 0.0668313333 / 0.1330622032 (+49.77%) | 0.06664277794 / 0.1324419146 (+49.68%) |

### Frozen teacher-forced metrics

The inputs and comparison outputs are the original BF16 reference tensors.
Each cell gives the measured distance and headroom against the bound below.

| Case | Stage | Max absolute | RMSE | Cosine distance | Max channel-relative L₂ | P99 channel-relative L₂ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| pear | `text_encoder` | 54 (+25.52%) | 0.1392016763 (+29.84%) | 4.416285064e-05 (+38.45%) | 0.1949960598 (+34.18%) | 0.1623624422 (+28.41%) |
| pear | `denoiser_00` | 0.134765625 (+73.46%) | 0.01205515395 (+67.20%) | 3.076939676e-05 (+93.14%) | 0.01294380901 (+74.07%) | 0.01212310468 (+74.91%) |
| pear | `scheduler_00` | 0 (exact zero) | 0 (exact zero) | 0 (exact zero) | 0 (exact zero) | 0 (exact zero) |
| pear | `denoiser_02` | 0.09765625 (+92.97%) | 0.01043449682 (+55.65%) | 3.811943222e-05 (+78.30%) | 0.01239188099 (+57.30%) | 0.01184300278 (+58.13%) |
| pear | `scheduler_02` | 0 (exact zero) | 0 (exact zero) | 0 (exact zero) | 0 (exact zero) | 0 (exact zero) |
| pear | `denoiser_03` | 0.09375 (+69.03%) | 0.01171159811 (+29.17%) | 4.807690755e-05 (+42.00%) | 0.01557749118 (+28.59%) | 0.01476762206 (+31.58%) |
| pear | `scheduler_03` | 0 (exact zero) | 0 (exact zero) | 0 (exact zero) | 0 (exact zero) | 0 (exact zero) |
| pear | `vae_decode` | 0.08203125 (+53.97%) | 0.003424724472 (+25.63%) | 1.687483441e-05 (+20.00%) | 0.006475992359 (+20.00%) | 0.006458119521 (+20.00%) |
| boat | `text_encoder` | 53 (+26.90%) | 0.1360552676 (+31.42%) | 4.215360709e-05 (+41.25%) | 0.1759764989 (+40.60%) | 0.1499442446 (+33.88%) |
| boat | `denoiser_00` | 0.1171875 (+76.92%) | 0.01028531121 (+72.01%) | 2.792774472e-05 (+93.78%) | 0.01088042992 (+78.20%) | 0.01002063724 (+79.26%) |
| boat | `scheduler_00` | 0 (exact zero) | 0 (exact zero) | 0 (exact zero) | 0 (exact zero) | 0 (exact zero) |
| boat | `denoiser_02` | 0.09375 (+93.25%) | 0.01140492228 (+51.52%) | 5.034278562e-05 (+71.34%) | 0.01544109567 (+46.79%) | 0.01495979428 (+47.11%) |
| boat | `scheduler_02` | 0 (exact zero) | 0 (exact zero) | 0 (exact zero) | 0 (exact zero) | 0 (exact zero) |
| boat | `denoiser_03` | 0.1262207031 (+58.31%) | 0.01168983518 (+29.30%) | 5.085525628e-05 (+38.65%) | 0.01745237834 (+20.00%) | 0.01726583118 (+20.00%) |
| boat | `scheduler_03` | 0 (exact zero) | 0 (exact zero) | 0 (exact zero) | 0 (exact zero) | 0 (exact zero) |
| boat | `vae_decode` | 0.05908203125 (+66.85%) | 0.002101625778 (+54.36%) | 1.119383576e-05 (+46.93%) | 0.005996452734 (+25.92%) | 0.005969231494 (+26.06%) |
| pitcher | `text_encoder` | 58 (+20.00%) | 0.158721239 (+20.00%) | 5.739986914e-05 (+20.00%) | 0.2369905575 (+20.00%) | 0.1814314509 (+20.00%) |
| pitcher | `denoiser_00` | 0.40625 (+20.00%) | 0.02939963599 (+20.00%) | 0.000359024652 (+20.00%) | 0.03993502032 (+20.00%) | 0.03865883861 (+20.00%) |
| pitcher | `scheduler_00` | 0 (exact zero) | 0 (exact zero) | 0 (exact zero) | 0 (exact zero) | 0 (exact zero) |
| pitcher | `denoiser_02` | 1.111328125 (+20.00%) | 0.01882155885 (+20.00%) | 0.0001405470585 (+20.00%) | 0.02321639969 (+20.00%) | 0.02262659559 (+20.00%) |
| pitcher | `scheduler_02` | 0 (exact zero) | 0 (exact zero) | 0 (exact zero) | 0 (exact zero) | 0 (exact zero) |
| pitcher | `denoiser_03` | 0.2421875 (+20.00%) | 0.01322835112 (+20.00%) | 6.631422355e-05 (+20.00%) | 0.01702051677 (+21.98%) | 0.01673763981 (+22.45%) |
| pitcher | `scheduler_03` | 0 (exact zero) | 0 (exact zero) | 0 (exact zero) | 0 (exact zero) | 0 (exact zero) |
| pitcher | `vae_decode` | 0.142578125 (+20.00%) | 0.003683985292 (+20.00%) | 1.648189763e-05 (+21.86%) | 0.006088514676 (+24.79%) | 0.006080902233 (+24.67%) |

The user froze these bounds at 1.25 × the largest measured value across
the three cases for each metric and stage, using the proposed numbers
as recorded. Each positive bound below applies independently to each
case. The three sampled Euler updates require exact zero deviation.

| Stage | Max absolute | RMSE | Cosine distance | Max channel-relative L₂ | P99 channel-relative L₂ |
| --- | ---: | ---: | ---: | ---: | ---: |
| `text_encoder` | 72.5 | 0.1984015487 | 7.174983643e-05 | 0.2962381969 | 0.2267893136 |
| `denoiser_00` | 0.5078125 | 0.03674954499 | 0.0004487808150 | 0.0499187754 | 0.04832354826 |
| `scheduler_00` | 0 | 0 | 0 | 0 | 0 |
| `denoiser_02` | 1.389160156 | 0.02352694856 | 0.0001756838231 | 0.02902049961 | 0.02828324449 |
| `scheduler_02` | 0 | 0 | 0 | 0 | 0 |
| `denoiser_03` | 0.302734375 | 0.0165354389 | 8.289277943e-05 | 0.02181547292 | 0.02158228897 |
| `scheduler_03` | 0 | 0 | 0 | 0 | 0 |
| `vae_decode` | 0.1782226562 | 0.004604981615 | 2.109354302e-05 | 0.008094990449 | 0.008072649402 |

### Independent review build follow-up

Native build candidate `006a65823c7da9811540d8106ed15674e8ad9c63`
addresses the independent clean-checkout build finding. It adds explicit
checksum-verified setup for CMake and the native sources, using the
Cargo-locked MLX C package. Both Cargo and CMake FetchContent ran offline
after the documented setup. The fresh `build/clean-target` CMake
configuration pointed to all five extracted source directories under the
native input lock's SHA-256-addressed path. The committed Metal wrapper
produced a Metal library with the same SHA-256 recorded above. The proof
ran on the same reference Mac and used only the
[README setup and test commands](engine-development.md#development-checks).

| Tier | Fresh-target check | Result |
| --- | --- | --- |
| Pure | `cargo fmt --check` | Passed |
| Pure | `cargo clippy --locked --workspace --all-targets -- -D warnings` | Passed |
| Pure | `cargo test --locked --workspace` | 26 passed and four ignored, including the opt-in model acceptance test. |
| GPU | `RESUT_GPU_TESTS=1 cargo test --locked -p resut-flux --test gpu -- --ignored --nocapture` | Passed |

The model acceptance executable was built. The independent review
reproduced the pear miss on the original comparison candidate. The
implementation follow-up reused that recorded result and left the
pipeline, comparison and frozen file intact.

### Bounded pear precision investigation

Inspected the unchanged pipeline on candidate
`006a65823c7da9811540d8106ed15674e8ad9c63`. The investigation found
no arithmetic or precision departure specified by the handoff.

| Boundary | Spec audit |
| --- | --- |
| Qwen conditioning | Causal and key-validity masking, grouped query heads, RMS ε = 10⁻⁶, normalization rounded before gain, half-head RoPE pairing, FP32 phase construction and BF16 sine and cosine match the shared Qwen specification at lines 34–64. The captured teacher-forced conditioning still has a nonzero deviation. [Shared Qwen spec](../specs/qwen3-and-vae.md#qwen3-conditioning). |
| FLUX denoiser | Adjacent pairs on four 32-feature rotary axes, FP32 phase and rotation arithmetic, BF16 multiplication of model time by 1000, and FP32 sinusoidal features rounded at the time MLP input match lines 62–80. The signed gates, modulation and residual order match lines 84–119. RMS and affine-free LayerNorm use ε = 10⁻⁶. Exact schedules and recorded model times passed in the acceptance run. [FLUX denoiser spec](../specs/flux2-klein-4b.md#flux-denoiser-blocks). |
| Euler scheduler | The FP32 sigma difference multiplies the widened BF16 velocity. The product rounds to BF16, the addition to the widened sample is FP32, and the update rounds to BF16. This follows FLUX lines 35–39. Every recorded teacher-forced scheduler update had zero measured deviation. [FLUX stage spec](../specs/flux2-klein-4b.md#flux2-klein-4b-distilled-text-to-image-reference). |
| Packed VAE latent | The implementation adds 0.0001 to the running variance, takes the square root, multiplies by the packed latent, adds the running mean and unpacks the spatial groups (FLUX lines 14–17). Passing each recorded BF16 final scheduler output through this implementation reproduced the recorded VAE input bit-for-bit for pear (32,768 values), boat (40,960) and pitcher (524,288). [FLUX stage spec](../specs/flux2-klein-4b.md#flux2-klein-4b-distilled-text-to-image-reference). |
| VAE and RGB | The decoder uses population group normalization over space and 32 channel groups with ε = 10⁻⁶, applying gain and bias before the BF16 output. Convolutions, residuals, attention and upsampling follow the shared spec at lines 75–106. The handoff specifies raw BF16 and final FP32 RGB boundaries and leaves internal bias, activation and kernel rounding unspecified. On recorded pear raw RGB, the specified scale and clamp produced a maximum difference of 0.001953125 from the recorded final RGB. That difference occurs downstream of the raw VAE gate. [Shared VAE spec](../specs/qwen3-and-vae.md#vae-decoder), [G3 boundary precision](G3-reference.md#verification-contract), [G3 accumulator limits](G3-reference.md#limits). |

The targeted diagnostic ran on the reference M5 Pro using the same Metal
build and read-only G5a store. It verified the approved manifest and each
tensor file it used. It traced the unchanged pear trajectory through the
last scheduler update and compared the unpacked latent with the recordings.
The values below use the original BF16 reference as target. Teacher-forced
RMSE uses the exact recorded input for that stage, per G3 lines 178–191.
[Teacher-forced input definitions](G3-reference.md#teacher-forced-stage-checks).

| Boundary | Engine trajectory RMSE | Engine trajectory cosine distance | Teacher-forced RMSE |
| --- | ---: | ---: | ---: |
| Text conditioning | 0.1392016763 | 0.000044162851 | 0.1392016763 |
| Denoiser 00 | 0.0540238618 | 0.0006177302 | 0.0120551540 |
| Scheduler 00 | 0.0030509446 | 0.0000051258 | 0 |
| Denoiser 02 | 0.0701689519 | 0.0017260834 | 0.0104344968 |
| Scheduler 02 | 0.0160174901 | 0.0002048343 | 0 |
| Denoiser 03 | 0.0766002061 | 0.0020548330 | 0.0117115981 |
| Scheduler 03 | 0.0634092216 | 0.0023657796 | 0 |
| VAE input | 0.1123984467 | 0.0023539661 | 0 |

The first denoiser difference grows with Engine conditioning on the same
initial noise, and the sample diverges across later updates despite the
zero fixed-input scheduler error. The packed-to-spatial transform carries
that difference into the decoder. On the recorded BF16 VAE input, the
isolated Engine decoder measured cosine distance 0.000016874834 from
recorded BF16 raw RGB and 0.003783964914 from the FP32 raw RGB witness.
The original reference BF16-to-FP32 raw RGB distance was 0.003763929269.
These are fixed-input diagnostics. The previously recorded Engine
trajectory distance of 0.0049132967742 was the gating result under schema 3.
The recorded data localizes drift before decode and does not establish a
specific kernel or rounding operation as its cause.

The one investigation ended with product code, the comparison, margins,
teacher-forced proposals and frozen tolerances untouched at the time.
The investigation ran only the targeted diagnostics. Local receipts are
`build/g5b-investigation/probe.log` and
`build/g5b-investigation/isolated-vae.log`.

## G5c — Public FLUX generation

Candidate `2e3d8312c71bc2cb3d3942ebad8e804181c31bff`. The reference host
was an Apple M5 Pro with 64 GiB, arm64 macOS 27.2.1 (26B131), Rust 1.99.1
and Xcode 27.2 (27B52). The session used the pinned
`tools/native/setup` and `. ./tools/native/env.sh`, with offline Cargo
builds and the retained verified model store opened read-only.

| Tier | Check | Result |
| --- | --- | --- |
| Pure | `cargo fmt --check` and standalone G1 draft formatting | Passed. |
| Pure | `cargo clippy --locked --workspace --all-targets -- -D warnings` | Passed. |
| Pure | `cargo test --locked --workspace` | 28 passed, five opt-in tests ignored. Included independent schema validation on live IPC/CLI, endpoint ownership, simultaneous start, stale-socket recovery, connection bounds, strict JSON and model-domain isolation. |
| GPU | `RESUT_GPU_TESTS=1 cargo test --locked -p resut-flux --test gpu -- --ignored --nocapture` | Synthetic BF16 matmul and Euler update passed. |
| GPU | Strict standalone `reference_gpu_oversize` using the [G1 command](G1-mlx-feasibility.md) | Child requested 41,747,103,744 bytes against a 41,747,087,360-byte buffer limit. It returned the synchronous size error, completed a matmul on the same stream and exited 0. |
| Model, public | `RESUT_GPU_TESTS=1 cargo test --locked --release -p resut --test daemon public_flux_daemon_acceptance -- --ignored --nocapture` | Passed AT-01 (FLUX), AT-03, AT-04 and AT-05 through `resut` and `resutd`. |
| Model, numerical | `RESUT_GPU_TESTS=1 cargo test --locked -p resut-flux --test model g3a_reference_acceptance -- --ignored --nocapture` | All 135 trajectory checks and 120 teacher-forced checks passed with frozen schema 4. |

The public model test verified the PNG signature and 256 × 256 dimensions.
The macOS image utility identified the file as PNG. Separate requests reused one resident model load. One active job
and two waiting jobs filled the test queue, and the next submission
returned `queue_full`. Cancellation was durable for both queued and running
jobs. A client disconnected after the queued event, and its job
succeeded. A later CLI job succeeded after running cancellation. Stop
drained a queued job and removed the socket. After a controlled kill
of the isolated daemon, the active and queued jobs became `interrupted`
on restart. The previously committed PNG, typed request, effective
settings and original build identity survived restart.

For AT-05, the estimate included all 14,078,577,094 converted weight
bytes. At the test budget of 19,327,352,832 bytes, the 1024 × 1024
request's estimated peak was 24,153,295,302 bytes and admission refused it.
The 256 × 256 request's estimated peak was 16,194,603,462 bytes. Invalid
dimensions, precision and step count created no jobs. The valid requests
that followed succeeded. Retention and OS pressure responses were
implemented, with physical memory pressure, disk-full and retention
exhaustion left outside this acceptance run.

The sanitized spec describes a seeded CPU normal draw and provides
serialized noise, with no reference seed-to-bytes algorithm. The public
CLI uses the [explicit Engine mapping](../adr/0012-flux-memory-and-seed.md).
Independent submissions with seed `000000000000002a` generated a bit-identical
PNG, with SHA-256
`03355bb3d520294e141e9254b53c107001e435b8eb4d77feeedbd2e18fc49097`.
A different seed produced a different PNG. G3a numerical comparison
continues to use the serialized samples.

The borderline G3a passes reproduced at logged precision. Pear final RGB
cosine distance was `7.2292849574e-4` against `7.2832944684e-4`
(0.74% headroom). Boat text-encoder cosine distance was
`7.6323717846e-5` against `7.9011725679e-5` (3.40% headroom).
Pear raw VAE cosine distance was `0.0049132967742` against `0.0061`
(19.45% headroom). The schema 4 tolerance file retained SHA-256
`a3845c574b124396498e89dc1b060bf6a72556f45299ac13645939a8f35024b2`.

This milestone exposes one pinned BF16 model and a managed PNG store.
Live model list and inspect use cached metadata and residency state.
Full verification runs at model load, and offline model inspection retains
its integrity checks. External cold/warm timing and memory measurement
belongs to the reviewer using the [public pear workload](engine-development.md#generate-the-pear-workload-through-the-cli).
Local command logs are under `build/g5c-*.log`.

### G5c review fixes

Candidate `cced9aad664cefbaf85a971c3196f353414e10a4` addresses B1 (RUN-005)
and N1 from Claude's review of `2e3d831` and `e2e0d7d`. On the same
M5 Pro with 64 GiB, the release CLI ran the four-step pear request at
three sizes using the default 48 GiB admission budget.

| Request | Model residency | Measured MLX job peak (bytes) | Estimated admission peak (bytes) | Measured MLX model-load peak (bytes) |
| --- | --- | ---: | ---: | ---: |
| 256 × 256 | Cold | 14,988,231,778 | 16,194,603,462 | 14,078,506,566 |
| 1024 × 1024 | Resident | 23,371,775,840 | 24,153,295,302 | — |
| 1536 × 1536 | Resident | 34,953,641,824 | 47,976,942,022 | — |
| 256 × 256 after 1536 × 1536 | Resident | 14,988,231,778 | 16,194,603,462 | — |

The public model test asserts a measured `high_water` observation from
`mlx_allocator` and checks that the peak falls within the estimate at
each admitted size. The cold job includes the load phase in its job
peak and reports the load peak separately. The resident 256 × 256 job
after the larger request reproduced the smaller peak. The MLX counters
cover allocator-tracked active bytes. macOS process footprint uses a
different scope. The 2048 × 2048 request returned `resource_refused`
before a job was created. Its conservative estimate was 106,697,198,022
bytes (about 107 GB), beyond physical memory on this host.

The new pure CLI test reproduces the former runtime-root failure and
checks the private-path diagnostic for both runtime and data root
overrides with a symlinked component. Neither override creates a
directory through the symlink.

| Tier | Check | Result |
| --- | --- | --- |
| Pure | `cargo fmt --check` and `cargo clippy --locked --workspace --all-targets -- -D warnings` | Passed. |
| Pure | `cargo test --locked --workspace` | 29 passed, five opt-in tests ignored. |
| Model, public | `RESUT_GPU_TESTS=1 cargo test --locked --release -p resut --test daemon public_flux_daemon_acceptance -- --ignored --nocapture` | Passed, including the measured peaks, admission refusal and existing daemon lifecycle checks. |

The G3a comparison stands on the verified `2e3d831` result. The pipeline
math, fixtures and frozen tolerances are unchanged. The external
cold/warm timing and process-memory measurement remains with the
reviewer. Local command logs are under `build/g5c-review-*.log`.

## Milestone records

Moved verbatim from `PLAN.md` on 2026-12-07 (last full version at commit
`9330b49`); only heading levels and relative links were adjusted. Requirement
IDs, decisions, candidates and review wording are unchanged.

### G4 — Public contracts and workspace foundation

- **Status:** done (Claude review 2026-12-06: approve, no blocking findings; merged to `main`) · **Role:** Codex implementation session · **Branch:** `m/g4-contracts`
- **Outcome:** the Engine's public, versioned contracts exist as schemas, Rust types and
  conformance fixtures that an independent client can use without Engine code.
- **Do:**
  - Create the production Cargo workspace (`crates/contracts` first; other crates only
    when a milestone needs them), `rust-toolchain.toml`, `CARGO_TARGET_DIR=build/target`,
    and a committed, documented solution for the Metal shader build (G1 follow-up 1).
  - Define and publish under `schemas/` (JSON Schema): generation request, result envelope,
    JSONL events, structured errors, capabilities/version handshake, job and model state
    machines, model manifest, and the external evidence bundle schema (MCP-005).
  - Decide and document IPC framing over the per-user Unix domain socket, exit codes,
    path/permission rules, request/event size limits, queue bounds and timeouts
    (API-001..008, RUN-002/003, DAT-005, NFR-005; OD-06, OD-09).
  - Write the compatibility policy (REL-002/003) and conformance fixtures under
    `schemas/fixtures/` covering success, every error class, cancellation, interruption,
    unsupported fields and incompatible versions.
  - Reconcile `docs/provenance/license-inventory.md` with the dependencies actually used
    (G0 follow-up).
- **Acceptance:** every fixture validates (or is rejected) exactly as labelled by both the
  JSON Schemas and the Rust types; state-machine tests cover every allowed and forbidden
  transition; `cargo fmt --check`, `cargo clippy -D warnings`, `cargo test --workspace`
  pass; ADRs cover each decision above. No daemon or model code yet.
- **Candidate:** `b9f39587f55599dc56660b42f22389a152bd4a87`.
  [Public schema guide](../../schemas/README.md), [ADRs](../adr/) and
  [implementation provenance](../provenance/sessions.md).
- **Checks:** pure tier on arm64 macOS 27.2.1 with Rust 1.99.1.
  `cargo fmt --check`, `cargo clippy --workspace -- -D warnings`,
  `cargo test --workspace` and all-target/all-feature Clippy passed.
  Ten tests checked 18 published schemas, 92 labelled cases and every
  one of the 110 job, model and daemon state pairs. The portable example's
  artifact length and SHA-256 matched. The license inventory covers
  all 80 locked registry packages and the selected G1 MLX tuple.
- **Metal build probe:** Xcode 27.2 with Metal 32023.922. The scoped wrapper
  compiled an original synthetic shader to a macOS MetalLib. Full native
  MLX rebuild, runtime Metal dispatch and model checks did not run.
- **Limits:** G4 implements the contracts and framing codec. Live
  CLI/daemon/MCP, filesystem authorization, scheduling, persistence and
  release checks await their runtime milestones. The schema describes
  JSON objects; generic Serde can also accept positional struct input.
  Strict JSON object shape and duplicate-member enforcement belong at
  the transport boundary.
- **Review:** candidate `b9f3958` (+ status commit `93b3aa1`). Reviewer re-ran
  `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings` and
  `cargo test --workspace`: all passed. Checked that fixtures are judged by an
  independent validator (`jsonschema`) on the published files and by Serde decoding,
  that published schemas are regenerated-and-compared, and that the three state
  matrices cover every pair via schema, decode and constructor. A boundary probe
  (prompt length in Unicode scalars incl. 4-byte and combining characters, seed
  format, negative/float dimensions, model/revision/profile shape, duplicate keys)
  showed schema and Rust agreeing on every case. Exit codes match API-003's
  proposal. ADRs 0001–0008 cover IPC framing/CLI output, paths/permissions, limits
  and timeouts, compatibility, Metal build, schema conformance, evidence/persistence
  and lifecycle. No daemon/model code; no Studio/Benchmark dependency. Follow-ups
  for later milestones (not blocking):
  1. G5c transport must reject non-object JSON (Serde accepts positional arrays for
     structs) and duplicate members before typed decoding, with tests.
  2. Width/height upper bounds and per-model parameter limits are enforced from
     capabilities, not the request schema; G5c admission tests must cover them.
  3. Metal wrapper is proven only by a synthetic shader compile; the first
     production MLX crate (G5b) must build through it and record that.

### G5b — FLUX.2 Klein 4B BF16 pipeline matches the reference

- **Status:** done (Claude review 2026-12-06: approve; tolerance amendment and teacher-forced freeze approved by the user 2026-12-06; merged to `main`) · **Role:** Codex implementation session · **Branch:** `m/g5b-flux-pipeline`
- **Outcome:** a typed Rust/MLX pipeline (Qwen3 conditioning, denoiser, scheduler, VAE)
  that reproduces the G3 reference within the frozen tolerances.
- **Do:** implement from `docs/specs/` (R1) only; exact stages bit-exact (tokens, masks,
  noise, schedule); teacher-forced per-stage tests using the recorded inputs; end-to-end
  comparison for pear, boat and pitcher against `docs/validation/tolerances.toml`;
  record measured teacher-forced deviations and propose their bars for the user freeze;
  domain-purity test (verification strategy §9); effective precision per component
  reported (MOD-004).
- **Acceptance:** all exact stages identical; every end-to-end and teacher-forced bar passes for all
  three cases; results in
  `docs/validation/RESULTS.md` including borderline passes; no optimization.
- **Candidate:** `da50b9894c285a3a5f43274e6725ce5f7ac8f101`.
  [G5b results](RESULTS.md) and
  [pipeline ADR](../adr/0010-flux-bf16-pipeline.md).
- **Checks:** formatting, all-target Clippy and the pure workspace suite
  passed (26 tests, including domain purity). Synthetic GPU and model smoke
  passed on the reference M5 Pro with 64 GiB and macOS 27.2.1. The production
  build used the ADR 0005 wrapper. Exact checks and paired visual review
  passed for pear, boat and pitcher. The approved G3a manifest and every
  reference file used were verified.
- **Decision (user, 2026-12-06):** the bounded investigation found no
  documented precision departure and observed drift accumulating from text
  conditioning through denoising. The user approved amending only pear
  raw VAE cosine distance from 0.004704911586340815 to 0.0061 and freezing
  the FLUX teacher-forced proposals, including zero scheduler deviation.
  Schema 4 SHA-256 is
  `a3845c574b124396498e89dc1b060bf6a72556f45299ac13645939a8f35024b2`.
- **Frozen result:** all 135 trajectory checks and 120 teacher-forced
  checks passed. Pear raw VAE cosine distance reproduced at 0.0049132967742
  (19.45% headroom). The two borderline passes were pear final RGB cosine
  distance (0.74% headroom) and boat text encoder cosine distance
  (3.40% headroom).
- **Independent review follow-up:** the reviewer reproduced the frozen miss.
  The candidate resolves the separate clean-checkout build finding with
  checksum-pinned local CMake and native inputs and offline test commands.
  Formatting, all-target Clippy and the pure workspace suite, including
  domain purity, passed with a fresh `build/clean-target`. The opt-in
  synthetic GPU check passed on the reference Mac. The reference
  comparison built with the workspace tests at that stage. The original
  schema 3 comparison candidate was `4be4f738767f6aaeb8e32def88924c09d4f53000`.
- **Bounded precision investigation:** the spec audit found no documented
  departure. The three fixed-input VAE unpack checks were bit-exact and the
  pear trace showed drift before decode. The isolated decoder on the
  recorded BF16 input measured 0.003783964914 cosine distance to the FP32
  witness.
- **Review limit:** reference noise replay uses serialized samples.
  Seed-to-noise parity is outside the demonstrated coverage.
- **Review (Claude, 2026-12-06):** final candidate `da50b98` (+ results `3271c7a`).
  Review history: (1) the first comparison run missed the frozen pear raw VAE cosine
  bar by 4.43%; the reviewer reproduced it exactly on the M5 Pro. (2) Blocking: the
  native MLX build depended on an uncommitted CMake download and pre-fetched sources
  in `build/`, so a clean checkout could not build; fixed in `006a658` (pinned,
  hash-checked `tools/native/setup`, offline build afterwards) and verified by the
  reviewer from a fresh target directory. This closes G4 follow-up 3. (3) The user
  chose a bounded investigation; it found no spec departure (`8af9953`). (4) The user
  approved, directly to the reviewer, widening only that bar to 0.0061 and freezing the
  FLUX teacher-forced bars (`tolerances.toml` schema 4, SHA-256
  `a3845c574b124396498e89dc1b060bf6a72556f45299ac13645939a8f35024b2`). The reviewer
  confirmed by diff that no other frozen value changed and that the acceptance test now
  gates on the teacher-forced bars, then re-ran with the documented setup: `cargo fmt
  --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test
  --workspace`, the GPU test and `g3a_reference_acceptance` — all 255 checks passed
  (135 trajectory, 120 teacher-forced). Visual check: engine and BF16 reference pear
  images are indistinguishable. Follow-ups (not blocking):
  1. Two borderline passes remain (pear final RGB cosine, 0.74% headroom; boat text
     encoder cosine, 3.40%). Any later change to kernels, MLX version or op order must
     re-run the G3a acceptance; expect these to fail first.
  2. Z-Image teacher-forced bars stay `pending-g5` until G6.
  3. Retained local inputs: `build/g5a-model-store` (28.1 GiB) and `artifacts/g3a`
     (APFS clone of the G3 worktree handoff) are needed by G5c/G6 acceptance runs.
  4. Seed-to-noise parity is not demonstrated (reference noise is replayed from
     serialized samples); G5c generation from a seed must address it.

### G5c — Daemon and CLI: first image through the public interface

- **Status:** done (2026-12-06) · **Role:** Codex implementation session · **Branch:** `m/g5c-daemon-cli`
- **Outcome:** `resut start`, `resut generate --request … [--detach] [--events jsonl]`,
  `resut job list|status|wait|cancel`, `resut stop` produce a FLUX PNG end to end, with the
  model resident across requests.
- **Do:** `resutd` owns MLX resources, residency, FIFO queue with bounded admission and one
  active job (RUN-001/002); cancellation, shutdown, restart marks orphans `interrupted`
  (RUN-003); admission memory estimate counting full resident weights and refusal before
  large allocations (RUN-004/005, G1 follow-ups 2–3, strict oversize test); effective
  settings and build identity in results (RUN-007, OBS-009 minimal); persisted job records
  (DAT-001); stale-socket and duplicate-daemon handling (API-007).
- **Acceptance:** AT-01 (FLUX part), AT-03, AT-04, AT-05 on the reference Mac; machine
  stdout only schema-valid JSON/JSONL; an external measurement (outside this repo, through
  the CLI only) records cold and warm end-to-end time and memory for the pear workload;
  this closes G5.

- **Candidate:** `cced9aad664cefbaf85a971c3196f353414e10a4` for renewed
  Claude review. The previous candidate `2e3d831` needed per-job MLX peaks
  and a clear diagnostic for symlinked root components. Both fixes are in
  the revised candidate. [Review verification](RESULTS.md#g5c-review-fixes).
- **Checks:** Apple M5 Pro, 64 GiB, arm64 macOS 27.2.1, Rust 1.99.1.
  Formatting, all-target Clippy and the pure workspace suite passed
  (29 tests). The opt-in public model tier passed AT-01 (FLUX), AT-03,
  AT-04 and AT-05 with the real CLI and daemon. Measured MLX job peaks
  were below their estimates at 256, 1024 and 1536 square.
  The BF16 check, strict oversized-allocation probe and G3a reference
  checks passed on `2e3d831`. Pipeline math and frozen schema 4 are
  unchanged. Pear final RGB and boat text-encoder cosine margins from
  that run were 0.74% and 3.40% respectively.
- **Limits:** one pinned BF16 model and managed PNG output. Public seed
  repeatability is bit-exact for the pear case. The sanitized reference
  handoff defines realized noise via fixtures, so G3a verifies parity
  using those samples. Normal offline model inspection still verifies
  hashes. The conservative 2048 × 2048 estimate is 106,697,198,022 bytes
  and admission refuses it on 64 GiB. Physical pressure and disk-full
  stress were outside this run.
- **Review:** approved by Claude on `cced9aa` (+ record `9e9bf92`). First candidate
  `2e3d831` returned for RUN-005 (no measured per-job peak; only post-job counters)
  and an opaque `Not a directory` error for symlinked roots; both fixed and checked.
  External measurement (outside the repo, CLI only, release build of `e2e0d7d`;
  harness and raw outputs in the workspace-only G5c logs): pear
  256×256, 4 steps: start 0.05 s, cold generate 12.9 s (includes load verification
  and weight load), warm 1.43 s ×2, three bit-identical PNGs, one model load;
  daemon phys_footprint 14 GB, peak RSS 11.4 GiB. Reviewer black-box probes: 2048²
  refused before admission (exit 7, no job created), 1024²/1536² succeeded,
  detached cancel → `cancelled`, `kill -9` during a job → restart recovers the
  stale socket and marks the job `interrupted`, non-object/duplicate/invalid/oversized
  frames rejected, duplicate `start` idempotent. Full suite (+ GPU tier) re-run on
  the merge commit. Follow-ups: (1) the planner is conservative (1536² estimate 48 GB
  vs measured 35 GB; 2048² always refused on 64 GiB although capabilities advertise
  2048) — calibrate when larger sizes matter; (2) 1024² margin is only 3% (23.37 vs
  24.15 GB), so re-measure peaks on any kernel/MLX change; (3) the G5b borderline
  passes and the re-run rule still hold; (4) physical memory-pressure and disk-full
  stress remain untested; (5) Z-Image teacher-forced bars stay `pending-g5` until G6.
  G5 is closed.

### G6 — Z-Image-Turbo through the same framework

Second initial model, pinned `Tongyi-MAI/Z-Image-Turbo@f332072aa78be7aecdf3ee76d5c247082da564a6`
([spec](../specs/z-image-turbo.md)). G6 extends the shared crates
(`resut-contracts`, `resut-model-store`, `resut-daemon`, `resut`) and adds one model
crate beside `resut-flux`; it does not build a second store, daemon or CLI. The
domain-purity test (verification strategy §9) stays in force and must also cover the
new model crate's boundary: model names, model math and image representation live
only in model crates. Same rules as G5: Codex implements, Claude reviews each
milestone, GPU sessions run unsandboxed only with the user's confirmation, no reading
of the research workspace, frozen tolerances are never relaxed. Order: G6a → G6b → G6c.

**Plan approved by the user 2026-12-06** (candidate `6d8d37c`: "Approve, start G6a").

**G6 closure condition (user, 2026-12-06):** G6 closes only when G6c is done **and** the
G6b FP32 boat/pitcher witness gap (R2) is either resolved or explicitly accepted by the
user. G6c and R2 run in parallel (user: "Both").

**G6 closed 2026-12-07.** The user accepted the measured R2 FP32 residual (relayed:
"tell the coordinate session to accept and close G6"): with TF32 disabled the Engine's
first-evaluation FP32 output lies inside the measured spread of valid FP32 reference
computations for pear, boat and pitcher. G6a, G6b, G6c and R2 are done and merged.

### G6b — Z-Image-Turbo BF16 pipeline matches the reference

- **Status:** done (Claude review 2026-12-06: approved; tolerance amendment and teacher-forced freeze approved by the user 2026-12-06; merged to `main`) · **Role:** Codex implementation session · **Branch:** `m/g6b-zimage-pipeline`
- **Outcome:** a Z-Image model crate runs the pinned BF16 pipeline from the verified
  G6a conversion and passes the frozen G3 Z-Image tolerances for pear, boat and pitcher.
- **Do:** implement from `docs/specs/z-image-turbo.md` (R1 block-level specs),
  `tests/fixtures/` and `docs/validation/` only; reuse the shared MLX helpers that
  G5b introduced where they are model-neutral (move them to a shared place rather than
  copy them); compare against the **BF16-cast reference** selected in G3a
  (`[reference_profiles.z-image-turbo]`: text encoder, transformer and VAE BF16; the
  all-FP32 run stays a witness only); exact stages bit-exact (tokens, masks, noise
  replay, schedule); per-stage end-to-end trajectory checks against the frozen bars;
  `denoiser_08` evaluated and reported but **non-gating** (`gating = false`, zero sigma
  delta in the final update); teacher-forced per-stage checks for the
  `[teacher_forced.z-image-turbo.*]` entries now `pending-g5`, recording measured
  deviations and **proposed** bars with the same method as FLUX
  (1.25 × the largest measured value, per stage); effective precision per component
  (MOD-004); results and borderline passes in `docs/validation/RESULTS.md`; extend
  `g3a_reference_acceptance` (or a sibling test) so both models gate in one opt-in run.
- **Acceptance:** all gating Z-Image trajectory checks pass on the reference Mac with
  `RESUT_GPU_TESTS=1`; FLUX G3a acceptance still passes unchanged; domain-purity test
  passes; teacher-forced bar proposal recorded with evidence; status `needs-user` for
  the teacher-forced freeze, then `review` once the user has frozen the bars and the
  acceptance gates on them.
- **Stop:** a frozen bar fails → record evidence, set `needs-user`, do not tune around
  it (G5b precedent: investigation first, any tolerance change is the user's decision).
  Teacher-forced bars are frozen only by the user. No optimization, no quantization
  (MOD-005), no daemon work.
- **Candidate:** `764b972fb5f718d12348fbe47a36748b6849dc28`. On 2026-12-06 the user approved
  “Widen both, freeze all,” amending only the two boat maximum
  absolute trajectory bounds and freezing the round-3 teacher-forced
  proposals in schema 5.
- **Checks:** formatting, workspace Clippy (standard and all targets)
  and the pure workspace suite passed (35 passed, nine opt-ins ignored).
  The combined model run on the reference M5 Pro, 64 GiB, passed all
  255 FLUX checks and all Z-Image exact checks, 150 frozen trajectory
  gates and 150 teacher-forced gates. Z-Image step 8 is diagnostic on
  the trajectory and gated on fixed inputs.
- **Evidence:** [Schema 5 decision and acceptance](RESULTS.md#g6b-schema-5-decision-and-acceptance)
  gives the digest, amended bounds and passing margins. The
  [bisect](RESULTS.md#g6b-bisect-and-final-verification)
  records the pear regression, R1 configuration and FP32 evidence.
- **Research follow-up:** record the verified BF16 decoder-shift
  rounding in the research-owned spec. Capture the G3a timestep,
  modulation and phase boundaries with operation dtypes to establish
  when the R1-observed rounding applies. Investigate the residual
  FP32 boat and pitcher gaps against the measured attention control.
- **Review (Claude, 2026-12-06):** approved on evidence commit `de6a3d6`
  (candidate `764b972`). The schema 5 diff changes only the two approved boat
  bounds (0.3418, 0.01554) and freezes the round-3 teacher-forced proposals as
  recorded; product source is unchanged from the reviewed `fb75efb`, and
  `docs/specs/` is untouched. `tolerances.toml` SHA-256
  `34d995368c5d3f504f8d4743e8dbb64453eb4f72c285ab8468037cba0d2a234a`. Reviewer
  re-run on the reference Mac: fmt, all-target Clippy, `cargo test --workspace`,
  and `RESUT_GPU_TESTS=1` G3a acceptance for FLUX and Z-Image all pass (one
  borderline pass: pitcher text_encoder p99 channel L2 at 96.5% of its bar;
  Z-Image peak 29,564,596,236 bytes). Note: `denoiser_08` teacher-forced is now
  gating (stricter than the original non-gating plan, within the approved
  freeze). Retained evidence: `build/g6b-bisect/` and the round-4 model log back
  RESULTS.md; `build/g6a-model-store` stays for G6c.

### G6c — Serve Z-Image through the daemon and CLI, model switching and admission

- **Status:** done (Claude review 2026-12-06: approved; merged to `main`) · **Role:** Codex implementation session · **Branch:** `m/g6c-zimage-serving`
- **Candidate:** `fd9801f2f30f9bb76363d0049b480df65b17bc32`.
- **Checks:** Pure tier passed formatting, all-target Clippy and the full workspace
  suite (37 tests passed). The serialized opt-in tiers passed the synthetic Metal
  test, both frozen schema 5 reference suites, the FLUX smoke and Z-Image
  diagnostics, and four public CLI model tests, including alternating-model
  lifecycle and both 2048 peak measurements.
- **Limits:** 2048 stays in capabilities with budget-based refusal at the default
  48 GiB. Successful 2048 runs used explicit 56 GiB (FLUX) and 61 GiB (Z-Image)
  budgets on the reference Mac. External cold/warm/switch timing and
  process-memory measurement remains with the reviewer. Serving ended at
  normal pressure with lower swap usage. The preliminary combined numerical
  replay saw a host-wide swap increase. Physical pressure and disk-full
  stress remain outside the milestone.
- **Evidence:** [G6c verification](RESULTS.md#g6c-two-model-daemon-serving)
  and [residency decision](../adr/0015-two-model-serving.md).
- **Outcome:** `resut generate` produces Z-Image and FLUX PNGs through the same daemon,
  with explicit model switching and memory admission that accounts for both models.
- **Do:** register the Z-Image profile in capabilities (sizes, steps, scheduler,
  guidance from the spec); explicit model switching and safe unloading (RUN-003):
  the daemon decides per job whether the other model stays resident or is unloaded
  first, and records that decision; admission estimates peak for the requested model
  and size plus whatever stays resident (both models' full resident weights counted
  when both are kept), refusing before allocation (RUN-004/005); per-job measured
  peak, current and estimated counters for both models (G5c fix carried forward);
  carried G5 item: calibrate the conservative activation estimate from measured peaks
  so that a 2048×2048 request is admitted when its measured peak fits the budget,
  keeping a margin and the refusal-before-allocation guarantee (G5c: 1536² estimate
  48 GB vs 35 GB measured; 2048² estimated 107 GB and always refused while
  capabilities advertise 2048) — if 2048 still cannot fit on 64 GiB, either lower the
  advertised maximum or keep the refusal, and record which; a 2048² measurement per
  model if admitted; seed repeatability for Z-Image (same seed → identical PNG).
- **Acceptance:** AT-01 completed for both models (valid PNG through the CLI, no
  Python or cloud process); AT-02 both models (G6b + FLUX G3a); AT-03/AT-04/AT-05
  re-run with jobs alternating FLUX and Z-Image from separate CLI processes (queue
  order, one active job, switching, cancel during a switch, restart → `interrupted`);
  a refusal when the switch or the combined residency would exceed the budget,
  followed by a successful job; external measurement through the CLI only (by the
  reviewer, outside the repo): cold, warm and switch times and memory for the pear
  workload on both models; carried G2 item: after the Z-Image runs, memory pressure
  and swap return to their pre-run level (record before/after; G2 saw Z-Image exceed
  the benchmark's swap-recovery screen) — if they do not, record it as a finding for
  the Benchmark's Z-Image timing baseline. G6 closes with G6c plus R2 (see the G6
  closure condition).
- **Stop:** physical memory-pressure and disk-full stress stay out of scope unless the
  user asks; any change to frozen tolerances, confirmed requirements or the advertised
  public limits beyond the 2048 decision above goes to the user.
- **Claude review (2026-12-06), candidate `03c3518` (code `fd9801f`):** approved, no
  blocking findings. Admission refuses before allocation at submit and re-plans at
  FIFO dispatch; a switch unloads the other model and clears the cache before load;
  the high-water mark spans starting residency, load and inference; the decision is
  persisted in an additive column (ADR 0015). Reviewer suite on the reference Mac:
  fmt, all-target Clippy, `cargo test --workspace`, and with `RESUT_GPU_TESTS=1` both
  G3a model suites and all four public CLI tests (two-model lifecycle, FLUX lifecycle,
  both explicit-budget 2048 runs) pass.
  **External CLI-only measurement** (pear 256², release build `03c3518` dirty=false,
  `logs/G6c-measure/`, outside the repo). Default budget: cold FLUX 12.7 s, warm FLUX
  1.4 s, cold Z-Image with FLUX retained 25.1 s, warm Z-Image 3.2 s, switch back to
  FLUX with both resident 1.6 s; fresh daemon cold Z-Image 22.8 s, warm 2.6 s, cold
  FLUX with Z-Image retained 14.5 s. Forced unload at a 30 GiB budget: FLUX → Z-Image
  23.3 s, Z-Image → FLUX 13.3 s, each switch recording the unloaded bytes and never
  holding both. Peak `resutd` RSS 20–25 GB; phys_footprint 14 GB (FLUX), 20 GB
  (Z-Image), 33 GB (both). Every measured MLX peak stayed below its estimate.
  Memory pressure stayed normal; swap 4,720 → 4,704 MiB across all runs, so the G2
  Z-Image swap-recovery concern did not reproduce on CLI serving (the host-wide
  increase during the combined AT-02 replay stays recorded as a Benchmark finding).
  G6 closed 2026-12-07 after the user accepted the R2 residual.
