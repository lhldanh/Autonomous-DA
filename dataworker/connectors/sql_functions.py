"""Allowlist of function names the SQL guard accepts without a typed sqlglot node (SEC-04).

sqlglot turns the functions it knows (``COUNT``, ``DATEDIFF``, ``COALESCE``...) into typed nodes;
every other call stays an ``Anonymous`` node. A name no engine would resolve (a UDF, a function
of another dialect, a typo) lands there, and so do Spark built-ins sqlglot has no node for. This
module lists the Spark SQL built-ins that are safe in a read-only analytics query; any other
anonymous call is rejected with ``unknown_function`` (a repairable error: the message lists close
names). The deny list in ``sql_guard`` still wins over this list.

Extension point: ``register_allowed_functions("my_fn", ...)`` at startup, or the environment
variable ``DATAWORKER_SQL_EXTRA_FUNCTIONS`` (comma separated) for UDFs a deployment registers on
purpose. Names are matched case-insensitively. Nothing else widens the list.
"""

from __future__ import annotations

import difflib
import os
import re

_NAME = re.compile(r"[a-z_][a-z0-9_]{0,63}")
ENV_VAR = "DATAWORKER_SQL_EXTRA_FUNCTIONS"

_BUILTINS = """
abs acos acosh add_months aggregate any any_value approx_count_distinct approx_percentile array
array_agg array_append array_compact array_contains array_distinct array_except array_insert
array_intersect array_join array_max array_min array_position array_prepend array_remove
array_repeat array_size array_sort array_union arrays_overlap arrays_zip ascii asin asinh atan
atan2 atanh avg base64 bigint bin binary bit_and bit_count bit_get bit_length bit_or bit_xor
bitmap_bit_position bitmap_bucket_number bool_and bool_or boolean bround btrim cardinality cast
cbrt ceil ceiling char char_length character_length chr coalesce collect_list collect_set concat
concat_ws contains conv corr cos cosh cot count count_if count_min_sketch covar_pop covar_samp
crc32 csc cume_dist curdate current_date current_timestamp current_timezone date date_add
date_diff date_format date_from_unix_date date_part date_sub date_trunc dateadd datediff day
dayofmonth dayofweek dayofyear decimal decode degrees dense_rank div double e element_at elt
encode endswith every exists exp explode explode_outer expm1 extract factorial filter
find_in_set first first_value flatten float floor forall format_number format_string from_csv
from_json from_unixtime from_utc_timestamp get get_json_object getbit greatest grouping
grouping_id hash hex histogram_numeric hour hypot if ifnull in initcap inline inline_outer instr
int isnan isnotnull isnull json_array_length json_object_keys json_tuple kurtosis lag last
last_day last_value lcase lead least left len length levenshtein like ln localtimestamp locate
log log10 log1p log2 lower lpad ltrim make_date make_dt_interval make_interval make_timestamp
make_ym_interval map map_concat map_contains_key map_entries map_filter map_from_arrays
map_from_entries map_keys map_values map_zip_with mask max max_by md5 mean median min min_by
minute mod mode monotonically_increasing_id month months_between named_struct nanvl negative
next_day not now nth_value ntile nullif nvl nvl2 octet_length or overlay parse_url percent_rank
percentile percentile_approx percentile_cont percentile_disc pi pmod posexplode posexplode_outer
position positive pow power printf quarter radians rand randn random range rank regexp
regexp_count regexp_extract regexp_extract_all regexp_instr regexp_like regexp_replace
regexp_substr repeat replace reverse right rint rlike round row_number rpad rtrim schema_of_csv
schema_of_json second sentences sequence sha sha1 sha2 shiftleft shiftright shiftrightunsigned
shuffle sign signum sin sinh size skewness slice smallint some sort_array soundex space split
split_part sqrt stack startswith std stddev stddev_pop stddev_samp str_to_map string string_agg
struct substr substring substring_index sum tan tanh timestamp timestamp_micros timestamp_millis
timestamp_seconds tinyint to_binary to_char to_csv to_date to_json to_number to_timestamp
to_unix_timestamp to_utc_timestamp transform transform_keys transform_values translate trim
trunc try_add try_avg try_cast try_divide try_element_at try_multiply try_subtract try_sum
try_to_binary try_to_number try_to_timestamp typeof ucase unbase64 unhex url_decode url_encode
try_url_decode unix_date unix_micros
unix_millis unix_seconds unix_timestamp upper var_pop var_samp variance weekday weekofyear
width_bucket window xpath_boolean xxhash64 year zip_with
""".split()  # noqa: SIM905  (one name per word keeps the list reviewable)

# Never allowed even if a deployment lists them in the extension point (they would also be caught
# by `DENIED_FUNCTIONS`, which is checked first): they reach the JVM, files, or session state.
_NEVER = frozenset({"reflect", "java_method", "try_reflect", "call_function", "input_file_name"})

ALLOWED_FUNCTIONS: frozenset[str] = frozenset(_BUILTINS)
_registered: set[str] = set()


def register_allowed_functions(*names: str) -> None:
    """Accept these function names (a UDF registered on purpose). Call once at startup."""
    for name in names:
        n = name.strip().lower()
        if not _NAME.fullmatch(n):
            raise ValueError(f"not a plain function name: {name!r}")
        if n in _NEVER:
            raise ValueError(f"function {n} cannot be allowed")
        _registered.add(n)


def _from_env() -> set[str]:
    out: set[str] = set()
    for raw in os.environ.get(ENV_VAR, "").split(","):
        n = raw.strip().lower()
        if n and _NAME.fullmatch(n) and n not in _NEVER:
            out.add(n)
    return out


def is_allowed_function(name: str) -> bool:
    n = name.lower()
    return n in ALLOWED_FUNCTIONS or n in _registered or n in _from_env()


def suggest(name: str, n: int = 3) -> list[str]:
    pool = sorted(ALLOWED_FUNCTIONS | _registered)
    return difflib.get_close_matches(name.lower(), pool, n=n, cutoff=0.7)
