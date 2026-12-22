#!/usr/bin/env python3
"""Writes settings_binding.json: settings overlays and what the oracle (the real engine host's
configuration binding, ConfigurationBinder 8.0.2 + System.Text.Json) makes of them.

Every case is run as `oracle game --seed 1 --settings <file>` with stdin closed: the result is
the init line's settings (recorded as the top-level keys that differ from the settings for
`{}`), a refusal (exit 2, the message after `oracle: game: `) or an exception (exit 1, the
first line after `oracle: unexpected failure: `).

Checked offline by `cargo test -p zooscape --test settings_binding` (the Rust binding,
`Settings::with_layers`, must give the recorded result) and live by `zs-verify settings` (the
oracle must still give it), which `zs-verify suite` runs.

    gen_settings_corpus.py [--oracle PATH] [--jobs N]

Cases: hand-written probes of the binder (value conversions, key casing, duplicate keys,
JSON syntax, byte order marks, PowerUps.Types) and seeded random overlays.
"""
import argparse
import base64
import concurrent.futures
import json
import os
import pathlib
import random
import subprocess
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[5]
OUT = HERE / "settings_binding.json"

# [name, text]: a text starting with "b64:" is the base64 of the file's bytes, other texts are
# written as UTF-8 (lone surrogates as their 3-byte encodings).
HAND = json.loads(r'''[
[
"null_int",
"{\"MaxTicks\": null}"
],
[
"empty_str_int",
"{\"MaxTicks\": \"\"}"
],
[
"null_worldmap",
"{\"WorldMap\": null}"
],
[
"types_bad_value",
"{\"PowerUps\": {\"Types\": {\"Scavenger\": {\"RarityWeight\": \"x\"}}}}"
],
[
"camel",
"{\"maxTicks\": 333, \"powerUps\": {\"distanceFromPlayers\": 7}}"
],
[
"comments_trailing",
"{\n // c\n \"MaxTicks\": 12, /* x */\n}"
],
[
"ws_int",
"{\"MaxTicks\": \" 12 \"}"
],
[
"plus_int",
"{\"MaxTicks\": \"+12\"}"
],
[
"hex0x",
"{\"MaxTicks\": \"0x1F\"}"
],
[
"hexhash",
"{\"MaxTicks\": \"#1F\"}"
],
[
"hexamp",
"{\"MaxTicks\": \"&h1F\"}"
],
[
"int_e3",
"{\"MaxTicks\": 1e3}"
],
[
"int_12_0",
"{\"MaxTicks\": 12.0}"
],
[
"dbl_amp",
"{\"PowerUps\": {\"SpawnInterval\": {\"StdDev\": \"&h2.5\"}}}"
],
[
"dbl_thousands",
"{\"PowerUps\": {\"SpawnInterval\": {\"StdDev\": \"1,000.5\"}}}"
],
[
"dbl_amp_thousands",
"{\"PowerUps\": {\"SpawnInterval\": {\"StdDev\": \"&h1,000.5\"}}}"
],
[
"dbl_inf_str",
"{\"PowerUps\": {\"SpawnInterval\": {\"StdDev\": \"Infinity\"}}}"
],
[
"dbl_nan_str",
"{\"PowerUps\": {\"SpawnInterval\": {\"StdDev\": \"nan\"}}}"
],
[
"dbl_1e400",
"{\"PowerUps\": {\"SpawnInterval\": {\"StdDev\": 1e400}}}"
],
[
"types_camel",
"{\"PowerUps\": {\"Types\": {\"powerPellet\": {\"RarityWeight\": 1}}}}"
],
[
"types_array",
"{\"PowerUps\": {\"Types\": [{\"RarityWeight\": 1}]}}"
],
[
"dup_case",
"{\"MaxTicks\": 1, \"maxTicks\": 2}"
],
[
"scalar_for_obj",
"{\"PowerUps\": 5}"
],
[
"obj_for_scalar",
"{\"MaxTicks\": {\"x\": 1}}"
],
[
"bool_int",
"{\"MaxTicks\": true}"
],
[
"num_worldmap",
"{\"WorldMap\": 5}"
],
[
"wrapper_lower",
"{\"gamesettings\": {\"MaxTicks\": 7}}"
],
[
"escape_key",
"{\"Max\\u0054icks\": 5}"
],
[
"nul_trailing",
"{\"MaxTicks\": \"5\\u0000\"}"
],
[
"nbsp",
"{\"MaxTicks\": \"\\u00a05\"}"
],
[
"int_overflow",
"{\"MaxTicks\": 2147483648}"
],
[
"int_min",
"{\"MaxTicks\": -2147483648}"
],
[
"dbl_tiny",
"{\"PowerUps\": {\"SpawnInterval\": {\"StdDev\": 1e-400}}}"
],
[
"dbl_negzero",
"{\"ScoreStreak\": {\"Max\": -0}}"
],
[
"root_array",
"[1,2]"
],
[
"types_zero_key",
"{\"PowerUps\": {\"Types\": {\"Scavenger\": {\"rarityweight\": 9}}}}"
],
[
"types_foo_empty",
"{\"PowerUps\": {\"Types\": {\"Foo\": \"\"}}}"
],
[
"types_foo_scalar",
"{\"PowerUps\": {\"Types\": {\"Foo\": 5}}}"
],
[
"types_foo_emptyobj",
"{\"PowerUps\": {\"Types\": {\"Foo\": {}}}}"
],
[
"types_scav_empty",
"{\"PowerUps\": {\"Types\": {\"Scavenger\": \"\"}}}"
],
[
"types_scav_null",
"{\"PowerUps\": {\"Types\": {\"Scavenger\": null}}}"
],
[
"int_empty_arr",
"{\"MaxTicks\": []}"
],
[
"int_arr",
"{\"MaxTicks\": [5]}"
],
[
"colon_key",
"{\"PowerUps:DistanceFromPlayers\": 7}"
],
[
"gs_empty_obj",
"{\"GameSettings\": {}, \"MaxTicks\": 9}"
],
[
"gs_scalar",
"{\"GameSettings\": 5, \"MaxTicks\": 9}"
],
[
"gs_both",
"{\"GameSettings\": {\"MaxTicks\": 5}, \"MaxTicks\": 9}"
],
[
"dbl_ws",
"{\"PowerUps\": {\"SpawnInterval\": {\"StdDev\": \"  2.5  \"}}}"
],
[
"dbl_plusdot",
"{\"PowerUps\": {\"SpawnInterval\": {\"StdDev\": \"+.5\"}}}"
],
[
"dbl_trailingdot",
"{\"PowerUps\": {\"SpawnInterval\": {\"StdDev\": \"5.\"}}}"
],
[
"dbl_exp",
"{\"PowerUps\": {\"SpawnInterval\": {\"StdDev\": \"1E+2\"}}}"
],
[
"dbl_hex",
"{\"PowerUps\": {\"SpawnInterval\": {\"StdDev\": \"0x10\"}}}"
],
[
"dbl_e_only",
"{\"PowerUps\": {\"SpawnInterval\": {\"StdDev\": \"1e\"}}}"
],
[
"dbl_dot_only",
"{\"PowerUps\": {\"SpawnInterval\": {\"StdDev\": \".\"}}}"
],
[
"dbl_nul",
"{\"PowerUps\": {\"SpawnInterval\": {\"StdDev\": \"2.5\\u0000\"}}}"
],
[
"dbl_inf_sym",
"{\"PowerUps\": {\"SpawnInterval\": {\"StdDev\": \"\\u221e\"}}}"
],
[
"dbl_inf_short",
"{\"PowerUps\": {\"SpawnInterval\": {\"StdDev\": \"inf\"}}}"
],
[
"dbl_long",
"{\"PowerUps\": {\"SpawnInterval\": {\"StdDev\": \"0.1000000000000000055511151231257827021181583404541015625\"}}}"
],
[
"dbl_long2",
"{\"PowerUps\": {\"SpawnInterval\": {\"StdDev\": 2.00000000000000011102230246251565404236316680908203125}}}"
],
[
"int_0x",
"{\"MaxTicks\": \"0x\"}"
],
[
"int_0x0x",
"{\"MaxTicks\": \"0x0x10\"}"
],
[
"int_hash_neg",
"{\"MaxTicks\": \"#-5\"}"
],
[
"int_hex_ffffffff",
"{\"MaxTicks\": \"0xFFFFFFFF\"}"
],
[
"int_hex_big",
"{\"MaxTicks\": \"0x100000000\"}"
],
[
"int_hash_only",
"{\"MaxTicks\": \"#\"}"
],
[
"int_hash_ws",
"{\"MaxTicks\": \" #1F \"}"
],
[
"int_amp_upper",
"{\"MaxTicks\": \"&H1f\"}"
],
[
"int_0X",
"{\"MaxTicks\": \"0X1f\"}"
],
[
"int_hex_plus",
"{\"MaxTicks\": \"0x+10\"}"
],
[
"int_hex_ws",
"{\"MaxTicks\": \"0x 10\"}"
],
[
"int_underscore",
"{\"MaxTicks\": \"1_000\"}"
],
[
"int_arabic",
"{\"MaxTicks\": \"\\u0663\"}"
],
[
"int_minus",
"{\"MaxTicks\": \"-\"}"
],
[
"int_zeros",
"{\"MaxTicks\": \"00012\"}"
],
[
"int_space_mid",
"{\"MaxTicks\": \"12 34\"}"
],
[
"int_ws_nul",
"{\"MaxTicks\": \"5 \\u0000\"}"
],
[
"int_negzero_raw",
"{\"MaxTicks\": -0}"
],
[
"int_neg_hex",
"{\"MaxTicks\": \"-0x10\"}"
],
[
"int_tab",
"{\"MaxTicks\": \"\\t7\\n\"}"
],
[
"int_fullwidth",
"{\"MaxTicks\": \"\\uff17\"}"
],
[
"dbl_plusinf",
"{\"PowerUps\": {\"SpawnInterval\": {\"StdDev\": \"+Infinity\"}}}"
],
[
"dbl_mnan",
"{\"PowerUps\": {\"SpawnInterval\": {\"StdDev\": \"-NaN\"}}}"
],
[
"dbl_negzero_str",
"{\"ScoreStreak\": {\"Max\": \"-0\"}}"
],
[
"wm_bool",
"{\"WorldMap\": false}"
],
[
"unknown_nested",
"{\"PowerUps\": {\"Types\": {\"Scavenger\": {\"RarityWeight\": 1, \"Bogus\": \"x\"}}}}"
],
[
"deep_value_obj",
"{\"PowerUps\": {\"Types\": {\"Scavenger\": {\"RarityWeight\": {\"a\": 1}}}}}"
],
[
"types_two_bad",
"{\"PowerUps\": {\"Types\": {\"Scavenger\": {\"RarityWeight\": \"x\"}, \"BigMooseJuice\": {\"Value\": \"y\"}}}}"
],
[
"dbl_amp25",
"{\"PowerUps\": {\"SpawnInterval\": {\"StdDev\": \"&h25\"}}}"
],
[
"dbl_amp_upper",
"{\"PowerUps\": {\"SpawnInterval\": {\"StdDev\": \"&H25\"}}}"
],
[
"dotless_i",
"{\"MaxT\u0131cks\": 5}"
],
[
"long_s",
"{\"MaxTick\u017f\": 5}"
],
[
"kelvin",
"{\"MaxTic\u212as\": 5}"
],
[
"dup_umlaut",
"{\"\u00c4\": 1, \"\u00e4\": 2}"
],
[
"dup_sigma",
"{\"\u03c3\": 1, \"\u03c2\": 2}"
],
[
"dup_sigma2",
"{\"\u03c3\": 1, \"\u03a3\": 2}"
],
[
"dup_mu",
"{\"\u00b5\": 1, \"\u039c\": 2}"
],
[
"dup_yuml",
"{\"\u00ff\": 1, \"\u0178\": 2}"
],
[
"dup_deseret",
"{\"\ud801\udc28\": 1, \"\ud801\udc00\": 2}"
],
[
"dup_dz",
"{\"\u01c5\": 1, \"\u01c4\": 2}"
],
[
"dup_iota",
"{\"\u1fb3\": 1, \"\u1fbc\": 2}"
],
[
"foo_null",
"{\"PowerUps\": {\"Types\": {\"Foo\": null}}}"
],
[
"foo_bad",
"{\"PowerUps\": {\"Types\": {\"Foo\": {\"RarityWeight\": \"x\"}}}}"
],
[
"foo_bogus",
"{\"PowerUps\": {\"Types\": {\"Foo\": {\"Bogus\": 1}}}}"
],
[
"foo_deep",
"{\"PowerUps\": {\"Types\": {\"Foo\": {\"RarityWeight\": {\"a\": 1}}}}}"
],
[
"wm_empty_foo",
"{\"WorldMap\": \"\", \"PowerUps\": {\"Types\": {\"Foo\": 1}}}"
],
[
"bom8",
"b64:77u/eyJNYXhUaWNrcyI6IDc3fQ=="
],
[
"bom16le",
"b64://57ACIATQBhAHgAVABpAGMAawBzACIAOgAgADcAOAB9AA=="
],
[
"bom16be",
"b64:/v8AewAiAE0AYQB4AFQAaQBjAGsAcwAiADoAIAA3ADkAfQ=="
],
[
"bom32le",
"b64://4AAHsAAAAiAAAATQAAAGEAAAB4AAAAVAAAAGkAAABjAAAAawAAAHMAAAAiAAAAOgAAACAAAAA4AAAAMAAAAH0AAAA="
],
[
"double_bom",
"b64:77u/77u/eyJNYXhUaWNrcyI6IDc3fQ=="
],
[
"bad_utf8_in_str",
"b64:eyJXb3JsZE1hcCI6ICJ4/yJ9"
],
[
"lone_surr_val",
"{\"WorldMap\": \"\\ud800\"}"
],
[
"lone_surr_key",
"{\"\\ud800\": 1}"
],
[
"lead_zero",
"{\"MaxTicks\": 012}"
],
[
"plus_num",
"{\"MaxTicks\": +1}"
],
[
"dot_num",
"{\"MaxTicks\": .5}"
],
[
"trailing_junk",
"{\"MaxTicks\": 1} x"
],
[
"trailing_comment",
"{\"MaxTicks\": 81} // c"
],
[
"empty_file",
""
],
[
"ws_file",
"  \n "
],
[
"nul_outside",
"{\"MaxTicks\": 1}\u0000"
],
[
"ctrl_in_str",
"{\"WorldMap\": \"a\tb\"}"
],
[
"single_quote",
"{'MaxTicks': 1}"
],
[
"null_overwrite",
"{\"MaxTicks\": 1, \"MaxTicks\": {}}"
],
[
"null_then_dup",
"{\"MaxTicks\": {}, \"MaxTicks\": 1}"
],
[
"colon_dup",
"{\"PowerUps\": {\"DistanceFromPlayers\": 1}, \"PowerUps:DistanceFromPlayers\": 2}"
],
[
"comma_only_obj",
"{,}"
],
[
"comma_arr",
"{\"x\": [1,]}"
],
[
"comma_arr2",
"{\"x\": [,]}"
],
[
"double_comma",
"{\"MaxTicks\": 1,,}"
],
[
"block_comment_unterminated",
"{\"MaxTicks\": 1} /* x"
],
[
"comment_in_key_pos",
"{/*c*/\"MaxTicks\"/*d*/:/*e*/82/*f*/}"
],
[
"slash_slash_cr",
"{\"MaxTicks\": 83 // c\r}"
],
[
"uescape_upper",
"{\"Max\\u0054\\u0069cks\": 84}"
],
[
"bad_escape",
"{\"MaxTicks\": \"\\x\"}"
],
[
"literal_True",
"{\"MaxTicks\": True}"
],
[
"literal_nan",
"{\"MaxTicks\": NaN}"
],
[
"exp_big_int",
"{\"MaxTicks\": 1E2}"
],
[
"minus_zero_dbl",
"{\"PowerUps\": {\"SpawnInterval\": {\"StdDev\": -0.0}}}"
],
[
"gs_wrapper_with_null",
"{\"GameSettings\": {\"MaxTicks\": {}}, \"MaxTicks\": 9}"
],
[
"gs_wrapper_arr",
"{\"GameSettings\": [1], \"MaxTicks\": 9}"
],
[
"key_empty",
"{\"\": 1, \"MaxTicks\": 85}"
],
[
"key_colon_lead",
"{\":MaxTicks\": 86}"
],
[
"key_colon_trail",
"{\"MaxTicks:\": 87}"
],
[
"key_double_colon",
"{\"PowerUps::DistanceFromPlayers\": 88}"
],
[
"depth63",
"{\"MaxTicks\": 91, \"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":1}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}"
],
[
"depth64",
"{\"MaxTicks\": 91, \"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":1}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}"
],
[
"depth65",
"{\"MaxTicks\": 91, \"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":{\"x\":1}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}"
],
[
"arr63",
"{\"MaxTicks\": 92, \"x\":[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[1]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]}"
],
[
"arr64",
"{\"MaxTicks\": 92, \"x\":[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[1]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]}"
],
[
"arr65",
"{\"MaxTicks\": 92, \"x\":[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[1]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]}"
],
[
"c_after_colon",
"{\"MaxTicks\":/*e*/93}"
],
[
"c_after_brace",
"{/*c*/\"MaxTicks\":94}"
],
[
"c_before_close",
"{\"MaxTicks\":95/*f*/}"
],
[
"c_after_comma",
"{\"MaxTicks\":96,/*g*/\"NumberOfBots\":4}"
],
[
"c_trailing_comma",
"{\"MaxTicks\":97,/*g*/}"
],
[
"c_trailing_comma2",
"{\"MaxTicks\":98/*g*/,}"
],
[
"c_start",
"/*z*/{\"MaxTicks\":99}"
],
[
"c_line_start",
"// hi\n{\"MaxTicks\":100}"
],
[
"c_in_arr",
"{\"x\":[/*a*/1/*b*/,/*c*/2/*d*/], \"MaxTicks\": 101}"
],
[
"c_arr_trailing",
"{\"x\":[1,/*c*/], \"MaxTicks\": 102}"
],
[
"slash_alone",
"{\"MaxTicks\":103}/"
],
[
"c_nested_star",
"{\"MaxTicks\":104/* a /* b */}"
],
[
"c_line_lf_in_block",
"{\"MaxTicks\":105/* a \n b */}"
],
[
"c_u2028",
"{\"MaxTicks\":106 // a\u2028 }"
],
[
"lone_low",
"{\"WorldMap\": \"\\udc00\"}"
],
[
"pair_ok",
"{\"WorldMap\": \"\\ud83d\\ude00\"}"
],
[
"nul_key",
"{\"Max\\u0000Ticks\": 1}"
],
[
"bom32be",
"b64:AAD+/wAAAHsAAAAiAAAATQAAAGEAAAB4AAAAVAAAAGkAAABjAAAAawAAAHMAAAAiAAAAOgAAACAAAAAxAAAAMAAAADcAAAB9"
],
[
"utf16_nobom",
"b64:ewAiAE0AYQB4AFQAaQBjAGsAcwAiADoAIAAxADAAOAB9AA=="
],
[
"trailing_comma_root_obj",
"{\"MaxTicks\": 109,}"
],
[
"ws_vt",
"{\u000b\"MaxTicks\": 110}"
],
[
"ws_nbsp",
"{\u00a0\"MaxTicks\": 111}"
],
[
"str_escaped_slash",
"{\"WorldMap\": \"generate:\\/\"}"
],
[
"big_exp",
"{\"PowerUps\": {\"SpawnInterval\": {\"StdDev\": 1e999999999999}}}"
],
[
"num_neg_exp",
"{\"PowerUps\": {\"SpawnInterval\": {\"StdDev\": 25e-1}}}"
],
[
"num_frac_noint",
"{\"PowerUps\": {\"SpawnInterval\": {\"StdDev\": 2.}}}"
],
[
"num_E_plus",
"{\"PowerUps\": {\"SpawnInterval\": {\"StdDev\": 2E+0}}}"
],
[
"num_minus_only",
"{\"MaxTicks\": -}"
],
[
"num_huge_digits",
"{\"PowerUps\": {\"SpawnInterval\": {\"StdDev\": 1111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111}}}"
],
[
"int_huge_digits",
"{\"MaxTicks\": \"00000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000007\"}"
],
[
"dbl_exp_huge_neg",
"{\"PowerUps\": {\"SpawnInterval\": {\"StdDev\": \"1e-99999999999\"}}}"
],
[
"dbl_exp_huge_pos_zero",
"{\"PowerUps\": {\"SpawnInterval\": {\"StdDev\": \"0e99999999999\"}}}"
],
[
"dbl_e_sign_only",
"{\"PowerUps\": {\"SpawnInterval\": {\"StdDev\": \"1e+\"}}}"
],
[
"dbl_lead_ws_nul",
"{\"PowerUps\": {\"SpawnInterval\": {\"StdDev\": \"\\u00002.5\"}}}"
],
[
"dbl_mid_nul",
"{\"PowerUps\": {\"SpawnInterval\": {\"StdDev\": \"2.5\\u0000\\u0000\"}}}"
],
[
"dbl_nul_ws",
"{\"PowerUps\": {\"SpawnInterval\": {\"StdDev\": \"2.5\\u0000 \"}}}"
],
[
"int_nul_ws",
"{\"MaxTicks\": \"5\\u0000 \"}"
],
[
"int_nul_x",
"{\"MaxTicks\": \"5\\u0000x\"}"
],
[
"int_ws_nul_ws",
"{\"MaxTicks\": \"5 \\u0000 \"}"
],
[
"dbl_nan_nul",
"{\"PowerUps\": {\"SpawnInterval\": {\"StdDev\": \"NaN\\u0000\"}}}"
],
[
"dbl_paren",
"{\"PowerUps\": {\"SpawnInterval\": {\"StdDev\": \"(2)\"}}}"
],
[
"dbl_trailing_sign",
"{\"PowerUps\": {\"SpawnInterval\": {\"StdDev\": \"2-\"}}}"
],
[
"dbl_currency",
"{\"PowerUps\": {\"SpawnInterval\": {\"StdDev\": \"\u00a42\"}}}"
],
[
"int_hex_nul",
"{\"MaxTicks\": \"0x1F\\u0000\"}"
],
[
"int_hash_lower",
"{\"MaxTicks\": \"#ff\"}"
],
[
"int_hex_7fffffff",
"{\"MaxTicks\": \"0x7FFFFFFF\"}"
],
[
"int_hex_80000000",
"{\"MaxTicks\": \"0x80000000\"}"
],
[
"int_hex_lead_zeros",
"{\"MaxTicks\": \"0x000000000000000001\"}"
],
[
"int_hex_g",
"{\"MaxTicks\": \"0x1G\"}"
],
[
"int_amp_0x",
"{\"MaxTicks\": \"&h0x10\"}"
],
[
"int_minus_ws",
"{\"MaxTicks\": \"- 5\"}"
],
[
"int_dbl_sign",
"{\"MaxTicks\": \"--5\"}"
],
[
"int_plus_minus",
"{\"MaxTicks\": \"+-5\"}"
],
[
"int_minus_zero",
"{\"MaxTicks\": \"-0\"}"
],
[
"int_neg_max",
"{\"MaxTicks\": \"-2147483649\"}"
],
[
"dbl_inf",
"{\"ScoreStreak\": {\"Max\": \"Infinity\", \"MultiplierGrowthFactor\": \"-Infinity\"}}"
]
]''')


def deep(n):
    """n nested objects ending in a MaxTicks value."""
    text = '"MaxTicks": 5'
    for _ in range(n - 1):
        text = '"X": {' + text + "}"
    return "{" + text + "}"


def scalar_types(keys):
    return '{"PowerUps": {"Types": {' + ", ".join(f'{json.dumps(k)}: 5' for k in keys) + "}}}"


NUMERIC_ONES = ["0" * k + "1" for k in range(12)] + [" 1", "+1", "1 ", "+01", " 01 ", "\t1"]
HAND += [
    # Keys equal under ConfigurationKeyComparer (int.TryParse == 1) but distinct strings: the
    # unstable introsort decides their order, the first one is reported.
    ["types_numeric_equal_17", scalar_types(NUMERIC_ONES[:17])],
    ["types_numeric_equal_18", scalar_types(NUMERIC_ONES[:18])],
    ["types_numeric_equal_rev", scalar_types(NUMERIC_ONES[::-1])],
    ["types_numeric_mixed_40", scalar_types(
        [k for pair in zip(NUMERIC_ONES, ["0" * k + "2" for k in range(18)]) for k in pair]
        + ["3", "03", "-1", "-01", "Scavenger", "scavenger "][:4])],
    # value1 - value2 wraps: an inconsistent comparer.
    ["types_numeric_wrap", scalar_types(["2147483647", "-2147483648", "-2", "0", "1",
                                         "1000000000", "-1000000000", "2000000000", "-3",
                                         "7", "2147483646", "-2147483647", "5", "6", "8",
                                         "9", "10", "11", "12"])],
    ["types_case_variants_children", json.dumps({"PowerUps": {"Types": {
        "scavenger": {"RarityWeight": 3, "Value": 1, "Duration": 2},
        "POWERPELLET": {"Value": 9}, "BigMooseJuice": {"RarityWeight": 1}}}})],
    ["types_case_variant_one", json.dumps({"PowerUps": {"Types": {"powerPellet": {"Value": 9}}}})],
    ["depth64_value", deep(64)],
    ["types_sort_many_variants", json.dumps({"PowerUps": {"Types": {
        f"{''.join(c.upper() if (k >> i) & 1 else c.lower() for i, c in enumerate(name))}_{k}": {"RarityWeight": 1}
        for name in ["scavenger", "powerpellet"] for k in range(12)}}})],
]

# ---------------------------------------------------------------- seeded random overlays
INTERVAL = {"Mean": "i", "StdDev": "d", "Min": "i", "Max": "i"}
SCHEMA = {
    "StartGameTimeout": "i", "TickDuration": "i", "MaxTicks": "i", "NumberOfBots": "bots",
    "CommandQueueSize": "i", "TicksBetweenZookeeperRetarget": "i", "PointsPerPellet": "i",
    "ScoreLossPercentage": "i", "Seed": "i",
    "ScoreStreak": {"MultiplierGrowthFactor": "d", "Max": "d", "ResetGrace": "i"},
    "Zookeepers": {"SpawnInterval": INTERVAL, "Max": "i"},
    "PowerUps": {"SpawnInterval": INTERVAL, "DistanceFromPlayers": "i",
                 "DistanceFromOtherPowerUps": "i", "Types": "types"},
    "Obstacles": {"SpawnInterval": INTERVAL, "DistanceFromPlayers": "i",
                  "DistanceFromPlayerSpawnPoints": "i", "DistanceFromOtherObstacles": "i"},
    "PelletRespawn": {"SpawnInterval": INTERVAL},
}
TYPE_NAMES = ["PowerPellet", "ChameleonCloak", "Scavenger", "BigMooseJuice"]


class Raw:
    """A JSON value written as is (number text, literals)."""

    def __init__(self, text):
        self.text = text


def casing(rng, key, p):
    if rng.random() >= p:
        return key
    return "".join(c.upper() if rng.random() < 0.5 else c.lower() for c in key)


def int_value(rng, bad):
    n = rng.choice([0, 1, 2, 3, 5, 7, 10, 25, 99, 250, 1000, -1, -7, 2147483647, -2147483648])
    if bad:
        return rng.choice(["1e3", "12.0", "x", "", None, True, "--5", "0x", "&h-1", "1_000",
                           Raw("1e2"), Raw("2.5"), "4294967296", "0x1FFFFFFFF"])
    form = rng.randrange(12)
    if form < 5 or (n < 0 and form == 6):
        return Raw(str(n))
    return [
        lambda: f"  {n} ", lambda: f"+{n}", lambda: f"{n}\u0000", lambda: f"\u00a0{n}\t",
        lambda: f"0x{n & 0xFFFFFFFF:X}", lambda: f"#{n & 0xFFFFFFFF:x}",
        lambda: f"&H{n & 0xFFFFFFFF:x}",
    ][form - 5]()


def double_value(rng, bad):
    if bad:
        return rng.choice(["&h2", "1,5", "", None, "inf", "1e", ".", "0x10", Raw("true")])
    return rng.choice([
        Raw("0.5"), Raw("2.5"), Raw("1e-3"), Raw("7"), Raw("-0.25"), Raw("1.25E+1"),
        Raw("0.1"), Raw("3.3000000000000003"), " 2.5 ", "NaN", "Infinity", "-infinity",
        "1E+2", ".5", "5.", "+3", "1e400", "-1e-400", "\u00a07.5",
    ])


def types_value(rng, p_bad):
    entries = []
    used = set()
    for _ in range(rng.randrange(0, 6)):
        roll = rng.random()
        if roll < 0.6:
            name = rng.choice(TYPE_NAMES)
        elif roll < 0.85:
            name = casing(rng, rng.choice(TYPE_NAMES), 1.0)
        else:
            name = rng.choice(["Foo", "Power Pellet", "0", "scavengers", "BigMooseJuice "])
        folded = name.upper()
        if folded in used and rng.random() > 0.05:
            continue
        used.add(folded)
        if rng.random() < 0.1:
            value = rng.choice([Raw("5"), "", None, {}, Raw("[]")])
        else:
            value = {}
            for field in ["RarityWeight", "Value", "Duration"]:
                if rng.random() < 0.6:
                    value[casing(rng, field, 0.2)] = int_value(rng, rng.random() < p_bad)
        entries.append((name, value))
    return entries


def random_object(rng, schema, p_case, p_bad):
    entries = []
    keys = list(schema)
    rng.shuffle(keys)
    for key in keys[: rng.randrange(1, min(len(keys), 6) + 1)]:
        kind = schema[key]
        name = casing(rng, key, p_case)
        if isinstance(kind, dict):
            if rng.random() < 0.05:
                entries.append((name, int_value(rng, False)))  # scalar for an object: ignored
                continue
            child = random_object(rng, kind, p_case, p_bad)
            if rng.random() < 0.2:
                entries += [(f"{name}:{k}", v) for k, v in child]  # a colon path
            else:
                entries.append((name, child))
        elif kind == "types":
            entries.append((name, types_value(rng, p_bad)))
        elif kind == "bots":
            entries.append((name, Raw(str(rng.randrange(1, 5)))))
        elif kind == "i":
            entries.append((name, int_value(rng, rng.random() < p_bad)))
        else:
            entries.append((name, double_value(rng, rng.random() < p_bad)))
    return entries


def render(rng, value, p_comment, p_trailing):
    def gap():
        return " /* c */ " if rng.random() < p_comment else " "

    if isinstance(value, Raw):
        return value.text
    if isinstance(value, list):  # entries of an object
        parts = [f"{json.dumps(k)}:{gap()}{render(rng, v, p_comment, p_trailing)}" for k, v in value]
        trailing = "," if parts and rng.random() < p_trailing else ""
        return "{" + gap() + ("," + gap()).join(parts) + trailing + gap() + "}"
    if isinstance(value, dict):
        return render(rng, list(value.items()), p_comment, p_trailing)
    return json.dumps(value, ensure_ascii=rng.random() < 0.5)


def random_case(rng, k):
    p_case = rng.choice([0.0, 0.1, 0.4])
    p_bad = rng.choice([0.0, 0.0, 0.02, 0.08])
    body = random_object(rng, SCHEMA, p_case, p_bad)
    if rng.random() < 0.1:
        body.append(("WorldMap", "generate:21|2|0.5|0.5"))
    if rng.random() < 0.2:
        outer = [(casing(rng, "GameSettings", 0.5), body)]
        if rng.random() < 0.3:
            outer.append(("MaxTicks", Raw("12345")))  # ignored next to a non-empty wrapper
        body = outer
    p_comment = 0.15 if rng.random() < 0.2 else 0.0
    p_trailing = 0.3 if rng.random() < 0.2 else 0.0
    return [f"random_{k:03d}", render(rng, body, p_comment, p_trailing)]


def case_bytes(text):
    if text.startswith("b64:"):
        return base64.b64decode(text[4:])
    return text.encode("utf-8", "surrogatepass")


def run_oracle(dotnet, oracle, data):
    with tempfile.NamedTemporaryFile("wb", suffix=".json", delete=False) as f:
        f.write(data)
        path = f.name
    try:
        env = dict(os.environ, DOTNET_CLI_TELEMETRY_OPTOUT="1", DOTNET_NOLOGO="1", HUSKY="0")
        p = subprocess.run([dotnet, oracle, "game", "--seed", "1", "--settings", path],
                           input=b"", capture_output=True, env=env, timeout=300)
    finally:
        os.unlink(path)
    out = p.stdout.decode("utf-8", "replace").splitlines()
    err = [line for line in p.stderr.decode("utf-8", "replace").splitlines() if line.strip()]
    first = err[0] if err else ""  # messages can end in spaces (a key " 01 ")
    if p.returncode == 0 and out:
        # The oracle prints -0.0 as "-0"; keep the sign (Python would read the integer 0).
        init = json.loads(out[0], parse_int=lambda s: -0.0 if s == "-0" else int(s))
        return {"settings": init["settings"]}
    if p.returncode == 2:
        for prefix in ("oracle: game: ", "oracle: "):
            if first.startswith(prefix):
                return {"refused": first[len(prefix):]}
    if p.returncode == 1 and first.startswith("oracle: unexpected failure: "):
        return {"exception": first[len("oracle: unexpected failure: "):]}
    raise SystemExit(f"unexpected oracle result: exit {p.returncode}: {first}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--oracle", default=str(ROOT / "dotnet/out/oracle/Oracle.dll"))
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--random", type=int, default=200)
    args = parser.parse_args()
    dotnet = os.path.expanduser("~/.dotnet/dotnet")
    rng = random.Random(20251221)
    cases = HAND + [random_case(rng, k) for k in range(args.random)]
    names = [name for name, _ in cases]
    assert len(set(names)) == len(names), "duplicate case names"
    base = run_oracle(dotnet, args.oracle, b"{}")["settings"]
    with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
        results = list(pool.map(lambda c: run_oracle(dotnet, args.oracle, case_bytes(c[1])), cases))
    records = []
    for (name, text), result in zip(cases, results):
        data = case_bytes(text)
        record = {"name": name}
        try:
            decoded = data.decode("utf-8")
            plain = not decoded.startswith("\ufeff")
        except UnicodeDecodeError:
            plain = False
        if plain:
            record["text"] = decoded
        else:
            record["base64"] = base64.b64encode(data).decode("ascii")
        if "settings" in result:
            record["oracle"] = {"settings": {k: v for k, v in result["settings"].items()
                                             if base.get(k) != v}}
        else:
            record["oracle"] = result
        records.append(record)
    corpus = {
        "description": "Settings overlays and the oracle's binding of them; see gen_settings_corpus.py.",
        "command_line": {"Seed": "1", "TickDuration": "1"},
        "base_settings": base,
        "settings_cases": records,
    }
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("{\n")
        for key in ["description", "command_line", "base_settings"]:
            f.write(f" {json.dumps(key)}: {json.dumps(corpus[key], ensure_ascii=True)},\n")
        f.write(' "settings_cases": [\n')
        f.write(",\n".join("  " + json.dumps(r, ensure_ascii=True) for r in records))
        f.write("\n ]\n}\n")
    kinds = {}
    for r in records:
        kind = next(iter(r["oracle"]))
        kinds[kind] = kinds.get(kind, 0) + 1
    print(f"{len(records)} cases -> {OUT} ({kinds})")


if __name__ == "__main__":
    main()
