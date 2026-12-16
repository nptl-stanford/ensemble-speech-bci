INSTRUCTED-DELAY SENTENCE PRODUCTION
Neural recordings from T12 and T16
===============================================================================

01   Dataset overview
02   Neural features and labels for decoding
03   T12  /  Channel lookup
04   T12  /  Spatial maps
05   T16  /  Channel lookup
06   T16  /  Spatial maps
07   NumPy reference for both participants


01   DATASET OVERVIEW
-------------------------------------------------------------------------------

T12 and T16 performed an instructed-delay sentence production task. Each array
recorded 64 channels. Each channel contributes two features per 20 ms bin.

Participant    Coverage           Arrays    Channels    Features per bin
-----------    ---------------    ------    --------    ----------------
T12            Bilateral               8         512               1,024
T16            Left hemisphere         4         256                 512

Array locations by Human Connectome Project (HCP) area

Participant    Hemisphere    Arrays    Area       Approximate location
-----------    ----------    ------    -------    -----------------------------
T12            Left               2    6v         Ventral precentral gyrus
                                  2    44         Inferior frontal gyrus
               Right              2    6v         Ventral precentral gyrus
                                  2    55b        Middle precentral gyrus

T16            Left               2    6d         Hand knob
                                  1    6v         Ventral precentral gyrus
                                  1    PEF/55b    Border of PEF and area 55b

Left area 44 is part of Broca's area. The T16 PEF/55b array lies at the
border of the premotor eye fields (PEF) and speech-related area 55b. 


02   NEURAL FEATURES AND LABELS FOR DECODING
-------------------------------------------------------------------------------

Field                          Contents
---------------------------    ------------------------------------------------
input_features                 Neural features rolling z-scored using the 
                               preceding 20 trials
unnormalized_input_features    Neural features before z-scoring
seq_class_ids                  Phoneme class IDs
transcription                  Sentence encoded as integer character codes
sentence_label                 Human-readable sentence

Feature order

Each 20 ms bin contains all threshold crossings (TX) followed by all spike 
bandpower values (SBP). Both blocks use the same channel order. All index 
ranges in the tables and maps are zero-based and inclusive.

Participant    Channel indices    TX feature indices    SBP feature indices
-----------    ---------------    ------------------    -------------------
T12              0–511              0–511                 512–1023
T16              0–255              0–255                 256–511

For channel c, read TX at feature index c and SBP at index c + N, where N is
the number of channels. For example, T12 channel 64 uses features 64 and 576.

Arrays in T12 area 44, T16 area 6d, and at the T16 PEF/55b border showed no 
significant phoneme tuning and were therefore excluded from decoding.


03   T12  /  CHANNEL LOOKUP
-------------------------------------------------------------------------------

The table follows the channel order in the released data. The maps in section
04 group the same arrays by anatomical location.

Array             Channels     HCP area    Position      Display rotation
--------------    ---------    --------    ----------    ----------------
left_i6v          0–63         6v          Inferior      0°
left_s6v          64–127       6v          Superior      0°
left_i44          128–191      44          Inferior      180°
left_s44          192–255      44          Superior      180°

right_s6v         256–319      6v          Superior      0°
right_i6v         320–383      6v          Inferior      0°
right_p55b        384–447      55b         Posterior     180°
right_a55b        448–511      55b         Anterior      180°


04   T12  /  SPATIAL MAPS
-------------------------------------------------------------------------------

Each number is a channel index. To plot one feature type, select its 512 values
in unscrambled channel order. Reshape each 64-channel block into an 8 × 8 grid
in column-major order, then apply the display rotation in section 03.

For both participants, rotations apply only to spatial visualization after
acquisition-channel unscrambling, and channel indices should stay fixed. Grid 
spacing and alignment are not equivalent to actual implant distances or angles.


04.1   Left hemisphere  /  Areas 44 and 6v

                       Superior ↑
       Anterior ←                      → Posterior
                       Inferior ↓

  left_s44 (192–255) — rotated 180°      left_s6v (64–127) — no rotation
  255 247 239 231 223 215 207 199        064 072 080 088 096 104 112 120
  254 246 238 230 222 214 206 198        065 073 081 089 097 105 113 121
  253 245 237 229 221 213 205 197        066 074 082 090 098 106 114 122
  252 244 236 228 220 212 204 196        067 075 083 091 099 107 115 123
  251 243 235 227 219 211 203 195        068 076 084 092 100 108 116 124
  250 242 234 226 218 210 202 194        069 077 085 093 101 109 117 125
  249 241 233 225 217 209 201 193        070 078 086 094 102 110 118 126
  248 240 232 224 216 208 200 192        071 079 087 095 103 111 119 127

  left_i44 (128–191) — rotated 180°      left_i6v (0–63) — no rotation
  191 183 175 167 159 151 143 135        000 008 016 024 032 040 048 056
  190 182 174 166 158 150 142 134        001 009 017 025 033 041 049 057
  189 181 173 165 157 149 141 133        002 010 018 026 034 042 050 058
  188 180 172 164 156 148 140 132        003 011 019 027 035 043 051 059
  187 179 171 163 155 147 139 131        004 012 020 028 036 044 052 060
  186 178 170 162 154 146 138 130        005 013 021 029 037 045 053 061
  185 177 169 161 153 145 137 129        006 014 022 030 038 046 054 062
  184 176 168 160 152 144 136 128        007 015 023 031 039 047 055 063


04.2   Right hemisphere  /  Area 55b

       The 55b pair lies superior to the 6v pair. The two 55b arrays
       are arranged diagonally, with right_a55b above and to the right
       of right_p55b in the implant view.

       Diagonal axes for right_p55b
       Superior  ↖            ↗ Anterior 
       Posterior ↙            ↘ Inferior 

  right_p55b (384–447) — rotated 180°    right_a55b (448–511) — rotated 180°
  447 439 431 423 415 407 399 391        511 503 495 487 479 471 463 455
  446 438 430 422 414 406 398 390        510 502 494 486 478 470 462 454
  445 437 429 421 413 405 397 389        509 501 493 485 477 469 461 453
  444 436 428 420 412 404 396 388        508 500 492 484 476 468 460 452
  443 435 427 419 411 403 395 387        507 499 491 483 475 467 459 451
  442 434 426 418 410 402 394 386        506 498 490 482 474 466 458 450
  441 433 425 417 409 401 393 385        505 497 489 481 473 465 457 449
  440 432 424 416 408 400 392 384        504 496 488 480 472 464 456 448


04.3   Right hemisphere  /  Area 6v

                        Superior ↑
       Posterior ←                      → Anterior
                        Inferior ↓

  right_s6v (256–319) — no rotation
  256 264 272 280 288 296 304 312
  257 265 273 281 289 297 305 313
  258 266 274 282 290 298 306 314
  259 267 275 283 291 299 307 315
  260 268 276 284 292 300 308 316
  261 269 277 285 293 301 309 317
  262 270 278 286 294 302 310 318
  263 271 279 287 295 303 311 319

  right_i6v (320–383) — no rotation
  320 328 336 344 352 360 368 376
  321 329 337 345 353 361 369 377
  322 330 338 346 354 362 370 378
  323 331 339 347 355 363 371 379
  324 332 340 348 356 364 372 380
  325 333 341 349 357 365 373 381
  326 334 342 350 358 366 374 382
  327 335 343 351 359 367 375 383


05   T16  /  CHANNEL LOOKUP
-------------------------------------------------------------------------------

All four arrays are in the left hemisphere. The array labeled 55b lies on
the PEF/55b border. The two dorsal premotor arrays are labeled v6d (ventral)
and d6d (dorsal).

Array     Channels     HCP area     Display rotation     Wire bundle exit
------    ---------    ---------    ----------------     ---------------------
55b       0–63         PEF/55b      0°                   Anterior–ventral
6v        64–127       6v           0°                   Anterior–dorsal
v6d       128–191      6d           180°                 Posterior
d6d       192–255      6d           180°                 Posterior


06   T16  /  SPATIAL MAPS
-------------------------------------------------------------------------------

The maps run from superior to inferior (d6d, v6d, 55b, 6v). For either TX or
SBP, start with 256 unscrambled channels. Reshape each 64-channel block into
an 8 × 8 grid in column-major order. Rotate only v6d and d6d by 180° for
display. The anatomical tilt of 55b and 6v requires no additional rotation.


06.1   Left hemisphere  /  Area 6d

                    Superior (dorsal)  ↑
       Anterior ←                          → Posterior
                    Inferior (ventral) ↓

  d6d (192–255) — rotated 180°
  255 247 239 231 223 215 207 199 
  254 246 238 230 222 214 206 198
  253 245 237 229 221 213 205 197
  252 244 236 228 220 212 204 196
  251 243 235 227 219 211 203 195
  250 242 234 226 218 210 202 194
  249 241 233 225 217 209 201 193
  248 240 232 224 216 208 200 192

  v6d (128–191) — rotated 180°
  191 183 175 167 159 151 143 135 
  190 182 174 166 158 150 142 134
  189 181 173 165 157 149 141 133
  188 180 172 164 156 148 140 132
  187 179 171 163 155 147 139 131
  186 178 170 162 154 146 138 130
  185 177 169 161 153 145 137 129
  184 176 168 160 152 144 136 128

06.2   Left hemisphere  /  Area 55b 

       Superior  ↖            ↗ Posterior 
       Anterior  ↙            ↘ Inferior 
  
  55b (0–63) — no rotation
  000 008 016 024 032 040 048 056 
  001 009 017 025 033 041 049 057  
  002 010 018 026 034 042 050 058
  003 011 019 027 035 043 051 059 
  004 012 020 028 036 044 052 060
  005 013 021 029 037 045 053 061
  006 014 022 030 038 046 054 062
  007 015 023 031 039 047 055 063

06.3   Left hemisphere  /  Area 6v

       The array is slightly tilted relative to the anatomical axes.

                    Superior (dorsal)  ↑
       Anterior ←                          → Posterior
                    Inferior (ventral) ↓

  6v (64–127) — no rotation
  064 072 080 088 096 104 112 120 
  065 073 081 089 097 105 113 121 
  066 074 082 090 098 106 114 122
  067 075 083 091 099 107 115 123
  068 076 084 092 100 108 116 124
  069 077 085 093 101 109 117 125
  070 078 086 094 102 110 118 126
  071 079 087 095 103 111 119 127


07   NUMPY REFERENCE FOR BOTH PARTICIPANTS
-------------------------------------------------------------------------------

Pass one unscrambled TX or SBP vector. Python slices exclude the stop index.
Use np.arange(512) for T12 or np.arange(256) for T16 to reproduce the maps.

import numpy as np

array_blocks = {
    "T12": {
        "left_i6v":   (0, 64),
        "left_s6v":   (64, 128),
        "left_i44":   (128, 192),
        "left_s44":   (192, 256),
        "right_s6v":  (256, 320),
        "right_i6v":  (320, 384),
        "right_p55b": (384, 448),
        "right_a55b": (448, 512),
    },
    "T16": {
        "55b": (0, 64),
        "6v":  (64, 128),
        "v6d": (128, 192),
        "d6d": (192, 256),
    },
}

rotate_180 = {
    "T12": {"left_i44", "left_s44", "right_p55b", "right_a55b"},
    "T16": {"v6d", "d6d"},
}

def get_spatial_grid(channels, array_name):
    channels = np.asarray(channels)
    if channels.shape == (512,):
        participant = "T12"
    elif channels.shape == (256,):
        participant = "T16"

    start, end = array_blocks[participant][array_name]
    grid = channels[start:end].reshape(8, 8, order="F")

    if array_name in rotate_180[participant]:
        grid = np.flipud(np.fliplr(grid))

    return grid

# Examples using channel IDs
t12_grid = get_spatial_grid(np.arange(512), "left_s44")
t16_grid = get_spatial_grid(np.arange(256), "v6d")
