#include <a.h>
#include "inc/guard.h"
#include "inc/guard.h"
#include "inc/once.h"
#include "inc/once.h"
#include <next.h>
#define HDR_MACRO "inc/guard.h"
#include HDR_MACRO
#define ANGLE_HDR <once.h>
#include ANGLE_HDR
int hdr_vals = A_HEADER_VAL + B_VAL + LOCAL_VAL + A2_VALUE + ONCE_VAL + NEXT_FIRST + NEXT_FOUND;

#define FOO 1
#define BAR 0
#if defined(FOO) && !defined(NO_SUCH)
int if_defined = 1;
#else
int if_defined = 0;
#endif
#if defined FOO
int if_defined_noparen = 1;
#endif
#if (-1 < 1U)
int unsigned_cmp = 0;
#else
int unsigned_cmp = 1;
#endif
#if (3 ? (0 ? 1 : 2) : 3) == 2
int nested_tern = 1;
#endif
#if ((1 << 5) == 32) && ((0xF0 & 0x0F) == 0) && ((0xF0 | 0x0F) == 0xFF) && ((0xF0 ^ 0xFF) == 0x0F)
int bitops = 1;
#endif
#if 'A' == 65 && '\n' == 10 && '\x41' == 65 && '\0' == 0
int chars = 1;
#endif
#if (1, 2) == 2
int comma_op = 1;
#endif
#if (1 + 2 * 3) == 7 && ((1 + 2) * 3) == 9 && (10 / 3) == 3 && (10 % 3) == 1
int prec_ops = 1;
#endif
#if (0xFFFFFFFFU > -1)
int unsigned_gt = 1;
#else
int unsigned_gt = 0;
#endif
#if 0 && (1 / 0)
int dead_div = 1;
#endif
#define CMP(a,b) ((a) < (b))
#define BIGNUM 100
#if CMP(BIGNUM, 200) && !CMP(200, BIGNUM)
int macro_if = 1;
#endif
#if 0
int dead_if = 1;
#elif 0
int dead_elif = 1;
#elif 1
int live_elif = 1;
#else
int dead_else = 1;
#endif
#if (1)
#if 0
int dead_nested = 1;
#else
int live_nested = 1;
#endif
#endif

#define ADD(a,b) ((a) + (b))
#define MUL(a,b) ((a) * (b))
#define WRAP(x) ADD(x, 1)
int nested_macro = ADD(MUL(2,3), ADD(4,5));
int nested2 = WRAP(WRAP(10));
#define EMPTY
#define OBJ 42
#define SELF SELF + 1
#define MUT_A MUT_B
#define MUT_B MUT_A
int self_ref = SELF;
int mutual = MUT_A;
int use_empty = EMPTY 7;
#define RECUR(x) RECUR(x)
#define FA(x) FB(x)
#define FB(x) FA(x)
int rec1 = RECUR(5);
int rec2 = FA(1);
#define FOO_FN() 77
int zero_arg = FOO_FN();

extern int printf(const char *, ...);
#define LOG(fmt, ...) printf(fmt, ##__VA_ARGS__)
#define LOG_SEP(fmt, ...) printf(fmt, __VA_ARGS__)
#define DBG(fmt, args...) printf(fmt, ##args)
int log1 = LOG("a");
int log2 = LOG("b", 1);
int log3 = LOG("c", OBJ);
int logsep = LOG_SEP("d", 1, 2);
int dbg1 = DBG("e");
int dbg2 = DBG("f", 2);
int dbg3 = DBG("g", OBJ);

#define STR1(x) #x
#define STR(x) STR1(x)
#define MY_VAL 42
const char *s_a = STR(  hello   world  );
const char *s_b = STR(MY_VAL);
const char *s_c = STR("a\nb\\c\"d");
const char *s_d = STR('\n');
const char *s_e = STR1(MY_VAL);

#define CAT1(a,b) a ## b
#define CAT(a,b) CAT1(a,b)
#define AB 123
int paste1 = CAT(1, 2);
int paste2 = CAT(foo, bar);
int paste3 = CAT(, leading_empty);
int paste4 = CAT(trailing_empty, );
#define NUM_PASTE(p) CAT(p, 7)
int paste5 = NUM_PASTE(AB);
int paste6 = CAT(MY, _VAL);
int paste7 = CAT1(MY_VAL, 7);

int line1 = __LINE__;
const char *file1 = __FILE__;
int ctr0 = __COUNTER__, ctr1 = __COUNTER__, ctr2 = __COUNTER__;
long stdc = __STDC__;
long stdcv = __STDC_VERSION__;

#pragma pack(push, 1)
struct Packed { char c; int x; };
#pragma pack(pop)

/* big block comment
 * filler line 0000 abcdefghijklmnopqrstuvwxyz
 * filler line 0001 abcdefghijklmnopqrstuvwxyz
 * filler line 0002 abcdefghijklmnopqrstuvwxyz
 * filler line 0003 abcdefghijklmnopqrstuvwxyz
 * filler line 0004 abcdefghijklmnopqrstuvwxyz
 * filler line 0005 abcdefghijklmnopqrstuvwxyz
 * filler line 0006 abcdefghijklmnopqrstuvwxyz
 * filler line 0007 abcdefghijklmnopqrstuvwxyz
 * filler line 0008 abcdefghijklmnopqrstuvwxyz
 * filler line 0009 abcdefghijklmnopqrstuvwxyz
 * filler line 0010 abcdefghijklmnopqrstuvwxyz
 * filler line 0011 abcdefghijklmnopqrstuvwxyz
 * filler line 0012 abcdefghijklmnopqrstuvwxyz
 * filler line 0013 abcdefghijklmnopqrstuvwxyz
 * filler line 0014 abcdefghijklmnopqrstuvwxyz
 * filler line 0015 abcdefghijklmnopqrstuvwxyz
 * filler line 0016 abcdefghijklmnopqrstuvwxyz
 * filler line 0017 abcdefghijklmnopqrstuvwxyz
 * filler line 0018 abcdefghijklmnopqrstuvwxyz
 * filler line 0019 abcdefghijklmnopqrstuvwxyz
 * filler line 0020 abcdefghijklmnopqrstuvwxyz
 * filler line 0021 abcdefghijklmnopqrstuvwxyz
 * filler line 0022 abcdefghijklmnopqrstuvwxyz
 * filler line 0023 abcdefghijklmnopqrstuvwxyz
 * filler line 0024 abcdefghijklmnopqrstuvwxyz
 * filler line 0025 abcdefghijklmnopqrstuvwxyz
 * filler line 0026 abcdefghijklmnopqrstuvwxyz
 * filler line 0027 abcdefghijklmnopqrstuvwxyz
 * filler line 0028 abcdefghijklmnopqrstuvwxyz
 * filler line 0029 abcdefghijklmnopqrstuvwxyz
 * filler line 0030 abcdefghijklmnopqrstuvwxyz
 * filler line 0031 abcdefghijklmnopqrstuvwxyz
 * filler line 0032 abcdefghijklmnopqrstuvwxyz
 * filler line 0033 abcdefghijklmnopqrstuvwxyz
 * filler line 0034 abcdefghijklmnopqrstuvwxyz
 * filler line 0035 abcdefghijklmnopqrstuvwxyz
 * filler line 0036 abcdefghijklmnopqrstuvwxyz
 * filler line 0037 abcdefghijklmnopqrstuvwxyz
 * filler line 0038 abcdefghijklmnopqrstuvwxyz
 * filler line 0039 abcdefghijklmnopqrstuvwxyz
 * filler line 0040 abcdefghijklmnopqrstuvwxyz
 * filler line 0041 abcdefghijklmnopqrstuvwxyz
 * filler line 0042 abcdefghijklmnopqrstuvwxyz
 * filler line 0043 abcdefghijklmnopqrstuvwxyz
 * filler line 0044 abcdefghijklmnopqrstuvwxyz
 * filler line 0045 abcdefghijklmnopqrstuvwxyz
 * filler line 0046 abcdefghijklmnopqrstuvwxyz
 * filler line 0047 abcdefghijklmnopqrstuvwxyz
 * filler line 0048 abcdefghijklmnopqrstuvwxyz
 * filler line 0049 abcdefghijklmnopqrstuvwxyz
 * filler line 0050 abcdefghijklmnopqrstuvwxyz
 * filler line 0051 abcdefghijklmnopqrstuvwxyz
 * filler line 0052 abcdefghijklmnopqrstuvwxyz
 * filler line 0053 abcdefghijklmnopqrstuvwxyz
 * filler line 0054 abcdefghijklmnopqrstuvwxyz
 * filler line 0055 abcdefghijklmnopqrstuvwxyz
 * filler line 0056 abcdefghijklmnopqrstuvwxyz
 * filler line 0057 abcdefghijklmnopqrstuvwxyz
 * filler line 0058 abcdefghijklmnopqrstuvwxyz
 * filler line 0059 abcdefghijklmnopqrstuvwxyz
 * filler line 0060 abcdefghijklmnopqrstuvwxyz
 * filler line 0061 abcdefghijklmnopqrstuvwxyz
 * filler line 0062 abcdefghijklmnopqrstuvwxyz
 * filler line 0063 abcdefghijklmnopqrstuvwxyz
 * filler line 0064 abcdefghijklmnopqrstuvwxyz
 * filler line 0065 abcdefghijklmnopqrstuvwxyz
 * filler line 0066 abcdefghijklmnopqrstuvwxyz
 * filler line 0067 abcdefghijklmnopqrstuvwxyz
 * filler line 0068 abcdefghijklmnopqrstuvwxyz
 * filler line 0069 abcdefghijklmnopqrstuvwxyz
 * filler line 0070 abcdefghijklmnopqrstuvwxyz
 * filler line 0071 abcdefghijklmnopqrstuvwxyz
 * filler line 0072 abcdefghijklmnopqrstuvwxyz
 * filler line 0073 abcdefghijklmnopqrstuvwxyz
 * filler line 0074 abcdefghijklmnopqrstuvwxyz
 * filler line 0075 abcdefghijklmnopqrstuvwxyz
 * filler line 0076 abcdefghijklmnopqrstuvwxyz
 * filler line 0077 abcdefghijklmnopqrstuvwxyz
 * filler line 0078 abcdefghijklmnopqrstuvwxyz
 * filler line 0079 abcdefghijklmnopqrstuvwxyz
 * filler line 0080 abcdefghijklmnopqrstuvwxyz
 * filler line 0081 abcdefghijklmnopqrstuvwxyz
 * filler line 0082 abcdefghijklmnopqrstuvwxyz
 * filler line 0083 abcdefghijklmnopqrstuvwxyz
 * filler line 0084 abcdefghijklmnopqrstuvwxyz
 * filler line 0085 abcdefghijklmnopqrstuvwxyz
 * filler line 0086 abcdefghijklmnopqrstuvwxyz
 * filler line 0087 abcdefghijklmnopqrstuvwxyz
 * filler line 0088 abcdefghijklmnopqrstuvwxyz
 * filler line 0089 abcdefghijklmnopqrstuvwxyz
 * filler line 0090 abcdefghijklmnopqrstuvwxyz
 * filler line 0091 abcdefghijklmnopqrstuvwxyz
 * filler line 0092 abcdefghijklmnopqrstuvwxyz
 * filler line 0093 abcdefghijklmnopqrstuvwxyz
 * filler line 0094 abcdefghijklmnopqrstuvwxyz
 * filler line 0095 abcdefghijklmnopqrstuvwxyz
 * filler line 0096 abcdefghijklmnopqrstuvwxyz
 * filler line 0097 abcdefghijklmnopqrstuvwxyz
 * filler line 0098 abcdefghijklmnopqrstuvwxyz
 * filler line 0099 abcdefghijklmnopqrstuvwxyz
 */
#define REDEF_VAL 100
int epoch1 = REDEF_VAL;
int pad_0000 = 0;
int pad_0001 = 1;
int pad_0002 = 2;
int pad_0003 = 3;
int pad_0004 = 4;
int pad_0005 = 5;
int pad_0006 = 6;
int pad_0007 = 7;
int pad_0008 = 8;
int pad_0009 = 9;
int pad_0010 = 10;
int pad_0011 = 11;
int pad_0012 = 12;
int pad_0013 = 13;
int pad_0014 = 14;
int pad_0015 = 15;
int pad_0016 = 16;
int pad_0017 = 17;
int pad_0018 = 18;
int pad_0019 = 19;
int pad_0020 = 20;
int pad_0021 = 21;
int pad_0022 = 22;
int pad_0023 = 23;
int pad_0024 = 24;
int pad_0025 = 25;
int pad_0026 = 26;
int pad_0027 = 27;
int pad_0028 = 28;
int pad_0029 = 29;
int pad_0030 = 30;
int pad_0031 = 31;
int pad_0032 = 32;
int pad_0033 = 33;
int pad_0034 = 34;
int pad_0035 = 35;
int pad_0036 = 36;
int pad_0037 = 37;
int pad_0038 = 38;
int pad_0039 = 39;
int pad_0040 = 40;
int pad_0041 = 41;
int pad_0042 = 42;
int pad_0043 = 43;
int pad_0044 = 44;
int pad_0045 = 45;
int pad_0046 = 46;
int pad_0047 = 47;
int pad_0048 = 48;
int pad_0049 = 49;
int pad_0050 = 50;
int pad_0051 = 51;
int pad_0052 = 52;
int pad_0053 = 53;
int pad_0054 = 54;
int pad_0055 = 55;
int pad_0056 = 56;
int pad_0057 = 57;
int pad_0058 = 58;
int pad_0059 = 59;
int pad_0060 = 60;
int pad_0061 = 61;
int pad_0062 = 62;
int pad_0063 = 63;
int pad_0064 = 64;
int pad_0065 = 65;
int pad_0066 = 66;
int pad_0067 = 67;
int pad_0068 = 68;
int pad_0069 = 69;
int pad_0070 = 70;
int pad_0071 = 71;
int pad_0072 = 72;
int pad_0073 = 73;
int pad_0074 = 74;
int pad_0075 = 75;
int pad_0076 = 76;
int pad_0077 = 77;
int pad_0078 = 78;
int pad_0079 = 79;
int pad_0080 = 80;
int pad_0081 = 81;
int pad_0082 = 82;
int pad_0083 = 83;
int pad_0084 = 84;
int pad_0085 = 85;
int pad_0086 = 86;
int pad_0087 = 87;
int pad_0088 = 88;
int pad_0089 = 89;
int pad_0090 = 90;
int pad_0091 = 91;
int pad_0092 = 92;
int pad_0093 = 93;
int pad_0094 = 94;
int pad_0095 = 95;
int pad_0096 = 96;
int pad_0097 = 97;
int pad_0098 = 98;
int pad_0099 = 99;
int pad_0100 = 100;
int pad_0101 = 101;
int pad_0102 = 102;
int pad_0103 = 103;
int pad_0104 = 104;
int pad_0105 = 105;
int pad_0106 = 106;
int pad_0107 = 107;
int pad_0108 = 108;
int pad_0109 = 109;
int pad_0110 = 110;
int pad_0111 = 111;
int pad_0112 = 112;
int pad_0113 = 113;
int pad_0114 = 114;
int pad_0115 = 115;
int pad_0116 = 116;
int pad_0117 = 117;
int pad_0118 = 118;
int pad_0119 = 119;
int pad_0120 = 120;
int pad_0121 = 121;
int pad_0122 = 122;
int pad_0123 = 123;
int pad_0124 = 124;
int pad_0125 = 125;
int pad_0126 = 126;
int pad_0127 = 127;
int pad_0128 = 128;
int pad_0129 = 129;
int pad_0130 = 130;
int pad_0131 = 131;
int pad_0132 = 132;
int pad_0133 = 133;
int pad_0134 = 134;
int pad_0135 = 135;
int pad_0136 = 136;
int pad_0137 = 137;
int pad_0138 = 138;
int pad_0139 = 139;
int pad_0140 = 140;
int pad_0141 = 141;
int pad_0142 = 142;
int pad_0143 = 143;
int pad_0144 = 144;
int pad_0145 = 145;
int pad_0146 = 146;
int pad_0147 = 147;
int pad_0148 = 148;
int pad_0149 = 149;
int pad_0150 = 150;
int pad_0151 = 151;
int pad_0152 = 152;
int pad_0153 = 153;
int pad_0154 = 154;
int pad_0155 = 155;
int pad_0156 = 156;
int pad_0157 = 157;
int pad_0158 = 158;
int pad_0159 = 159;
int pad_0160 = 160;
int pad_0161 = 161;
int pad_0162 = 162;
int pad_0163 = 163;
int pad_0164 = 164;
int pad_0165 = 165;
int pad_0166 = 166;
int pad_0167 = 167;
int pad_0168 = 168;
int pad_0169 = 169;
int pad_0170 = 170;
int pad_0171 = 171;
int pad_0172 = 172;
int pad_0173 = 173;
int pad_0174 = 174;
int pad_0175 = 175;
int pad_0176 = 176;
int pad_0177 = 177;
int pad_0178 = 178;
int pad_0179 = 179;
int pad_0180 = 180;
int pad_0181 = 181;
int pad_0182 = 182;
int pad_0183 = 183;
int pad_0184 = 184;
int pad_0185 = 185;
int pad_0186 = 186;
int pad_0187 = 187;
int pad_0188 = 188;
int pad_0189 = 189;
int pad_0190 = 190;
int pad_0191 = 191;
int pad_0192 = 192;
int pad_0193 = 193;
int pad_0194 = 194;
int pad_0195 = 195;
int pad_0196 = 196;
int pad_0197 = 197;
int pad_0198 = 198;
int pad_0199 = 199;
int pad_0200 = 200;
int pad_0201 = 201;
int pad_0202 = 202;
int pad_0203 = 203;
int pad_0204 = 204;
int pad_0205 = 205;
int pad_0206 = 206;
int pad_0207 = 207;
int pad_0208 = 208;
int pad_0209 = 209;
int pad_0210 = 210;
int pad_0211 = 211;
int pad_0212 = 212;
int pad_0213 = 213;
int pad_0214 = 214;
int pad_0215 = 215;
int pad_0216 = 216;
int pad_0217 = 217;
int pad_0218 = 218;
int pad_0219 = 219;
int pad_0220 = 220;
int pad_0221 = 221;
int pad_0222 = 222;
int pad_0223 = 223;
int pad_0224 = 224;
int pad_0225 = 225;
int pad_0226 = 226;
int pad_0227 = 227;
int pad_0228 = 228;
int pad_0229 = 229;
int pad_0230 = 230;
int pad_0231 = 231;
int pad_0232 = 232;
int pad_0233 = 233;
int pad_0234 = 234;
int pad_0235 = 235;
int pad_0236 = 236;
int pad_0237 = 237;
int pad_0238 = 238;
int pad_0239 = 239;
int pad_0240 = 240;
int pad_0241 = 241;
int pad_0242 = 242;
int pad_0243 = 243;
int pad_0244 = 244;
int pad_0245 = 245;
int pad_0246 = 246;
int pad_0247 = 247;
int pad_0248 = 248;
int pad_0249 = 249;
int pad_0250 = 250;
int pad_0251 = 251;
int pad_0252 = 252;
int pad_0253 = 253;
int pad_0254 = 254;
int pad_0255 = 255;
int pad_0256 = 256;
int pad_0257 = 257;
int pad_0258 = 258;
int pad_0259 = 259;
int pad_0260 = 260;
int pad_0261 = 261;
int pad_0262 = 262;
int pad_0263 = 263;
int pad_0264 = 264;
int pad_0265 = 265;
int pad_0266 = 266;
int pad_0267 = 267;
int pad_0268 = 268;
int pad_0269 = 269;
int pad_0270 = 270;
int pad_0271 = 271;
int pad_0272 = 272;
int pad_0273 = 273;
int pad_0274 = 274;
int pad_0275 = 275;
int pad_0276 = 276;
int pad_0277 = 277;
int pad_0278 = 278;
int pad_0279 = 279;
int pad_0280 = 280;
int pad_0281 = 281;
int pad_0282 = 282;
int pad_0283 = 283;
int pad_0284 = 284;
int pad_0285 = 285;
int pad_0286 = 286;
int pad_0287 = 287;
int pad_0288 = 288;
int pad_0289 = 289;
int pad_0290 = 290;
int pad_0291 = 291;
int pad_0292 = 292;
int pad_0293 = 293;
int pad_0294 = 294;
int pad_0295 = 295;
int pad_0296 = 296;
int pad_0297 = 297;
int pad_0298 = 298;
int pad_0299 = 299;
int pad_0300 = 300;
int pad_0301 = 301;
int pad_0302 = 302;
int pad_0303 = 303;
int pad_0304 = 304;
int pad_0305 = 305;
int pad_0306 = 306;
int pad_0307 = 307;
int pad_0308 = 308;
int pad_0309 = 309;
int pad_0310 = 310;
int pad_0311 = 311;
int pad_0312 = 312;
int pad_0313 = 313;
int pad_0314 = 314;
int pad_0315 = 315;
int pad_0316 = 316;
int pad_0317 = 317;
int pad_0318 = 318;
int pad_0319 = 319;
int pad_0320 = 320;
int pad_0321 = 321;
int pad_0322 = 322;
int pad_0323 = 323;
int pad_0324 = 324;
int pad_0325 = 325;
int pad_0326 = 326;
int pad_0327 = 327;
int pad_0328 = 328;
int pad_0329 = 329;
int pad_0330 = 330;
int pad_0331 = 331;
int pad_0332 = 332;
int pad_0333 = 333;
int pad_0334 = 334;
int pad_0335 = 335;
int pad_0336 = 336;
int pad_0337 = 337;
int pad_0338 = 338;
int pad_0339 = 339;
int pad_0340 = 340;
int pad_0341 = 341;
int pad_0342 = 342;
int pad_0343 = 343;
int pad_0344 = 344;
int pad_0345 = 345;
int pad_0346 = 346;
int pad_0347 = 347;
int pad_0348 = 348;
int pad_0349 = 349;
int pad_0350 = 350;
int pad_0351 = 351;
int pad_0352 = 352;
int pad_0353 = 353;
int pad_0354 = 354;
int pad_0355 = 355;
int pad_0356 = 356;
int pad_0357 = 357;
int pad_0358 = 358;
int pad_0359 = 359;
int pad_0360 = 360;
int pad_0361 = 361;
int pad_0362 = 362;
int pad_0363 = 363;
int pad_0364 = 364;
int pad_0365 = 365;
int pad_0366 = 366;
int pad_0367 = 367;
int pad_0368 = 368;
int pad_0369 = 369;
int pad_0370 = 370;
int pad_0371 = 371;
int pad_0372 = 372;
int pad_0373 = 373;
int pad_0374 = 374;
int pad_0375 = 375;
int pad_0376 = 376;
int pad_0377 = 377;
int pad_0378 = 378;
int pad_0379 = 379;
int pad_0380 = 380;
int pad_0381 = 381;
int pad_0382 = 382;
int pad_0383 = 383;
int pad_0384 = 384;
int pad_0385 = 385;
int pad_0386 = 386;
int pad_0387 = 387;
int pad_0388 = 388;
int pad_0389 = 389;
int pad_0390 = 390;
int pad_0391 = 391;
int pad_0392 = 392;
int pad_0393 = 393;
int pad_0394 = 394;
int pad_0395 = 395;
int pad_0396 = 396;
int pad_0397 = 397;
int pad_0398 = 398;
int pad_0399 = 399;
int pad_0400 = 400;
int pad_0401 = 401;
int pad_0402 = 402;
int pad_0403 = 403;
int pad_0404 = 404;
int pad_0405 = 405;
int pad_0406 = 406;
int pad_0407 = 407;
int pad_0408 = 408;
int pad_0409 = 409;
int pad_0410 = 410;
int pad_0411 = 411;
int pad_0412 = 412;
int pad_0413 = 413;
int pad_0414 = 414;
int pad_0415 = 415;
int pad_0416 = 416;
int pad_0417 = 417;
int pad_0418 = 418;
int pad_0419 = 419;
#undef REDEF_VAL
#define REDEF_VAL 200
int epoch2 = REDEF_VAL;
#define NEW_AFTER 300
int epoch3 = NEW_AFTER;
double fval = 1.5e+2;
unsigned long long big = 0xFFFFFFFFFFFFFFFFULL;
char ch = '\n';
