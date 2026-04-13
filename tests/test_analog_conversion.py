"""Tests for ai/ao analog conversion (convert=True).

Verifies that when ``convert=True`` is passed to ``builder.aIn`` or
``builder.aOut``, the full EPICS RVAL<->VAL conversion chain is
enabled (LINR, ESLO, EOFF, SMOO, etc.), and that the property can
be toggled at runtime.

Tests use ``sim_analog_conversion_ioc.py`` running in a subprocess.
"""

import time
import pytest

from multiprocessing.connection import Listener

import cothread
from cothread.catools import caget, caput, FORMAT_CTRL

from conftest import (
    requires_cothread, ADDRESS, TIMEOUT,
    select_and_recv,
)


# ---------------------------------------------------------------- #
# Helpers                                                          #
# ---------------------------------------------------------------- #

def _pv(prefix, suffix):
    return f"{prefix}:{suffix}"


def _set_and_wait(conn, rec_name, value, sleep=0.5):
    """Tell the IOC to set() a value on a record, wait for processing."""
    conn.send(("set", rec_name, value))
    reply = conn.recv()
    assert reply == "OK", f"set command failed: {reply}"
    cothread.Sleep(sleep)


# ================================================================ #
#  1.  ai with convert=True: SLOPE conversion                      #
# ================================================================ #

@requires_cothread
class TestAiConvert:
    """ai record with convert=True, LINR=SLOPE, ESLO=0.001."""

    def test_rval_to_val_basic(self, analog_conversion_ioc):
        """set(1000) → RVAL=1000 → VAL = 1000*0.001 = 1.0"""
        p = analog_conversion_ioc.pv_prefix
        with Listener(ADDRESS) as listener, \
                listener.accept() as conn:
            select_and_recv(conn, "R")

            _set_and_wait(conn, "AI-CONV", 1000)
            val = caget(_pv(p, "AI-CONV"), timeout=TIMEOUT)
            assert val == pytest.approx(1.0, abs=1e-4), \
                f"Expected 1.0, got {val}"

            conn.send("D")

    def test_rval_to_val_negative(self, analog_conversion_ioc):
        """set(-5000) → RVAL=-5000 → VAL = -5000*0.001 = -5.0"""
        p = analog_conversion_ioc.pv_prefix
        with Listener(ADDRESS) as listener, \
                listener.accept() as conn:
            select_and_recv(conn, "R")

            _set_and_wait(conn, "AI-CONV", -5000)
            val = caget(_pv(p, "AI-CONV"), timeout=TIMEOUT)
            assert val == pytest.approx(-5.0, abs=1e-4)

            conn.send("D")

    def test_rval_to_val_zero(self, analog_conversion_ioc):
        """set(0) → RVAL=0 → VAL = 0*0.001 = 0.0"""
        p = analog_conversion_ioc.pv_prefix
        with Listener(ADDRESS) as listener, \
                listener.accept() as conn:
            select_and_recv(conn, "R")

            _set_and_wait(conn, "AI-CONV", 0)
            val = caget(_pv(p, "AI-CONV"), timeout=TIMEOUT)
            assert val == pytest.approx(0.0, abs=1e-6)

            conn.send("D")

    def test_rval_field_is_written(self, analog_conversion_ioc):
        """Verify that the RVAL field is actually populated."""
        p = analog_conversion_ioc.pv_prefix
        with Listener(ADDRESS) as listener, \
                listener.accept() as conn:
            select_and_recv(conn, "R")

            _set_and_wait(conn, "AI-CONV", 2000)
            rval = caget(_pv(p, "AI-CONV.RVAL"), timeout=TIMEOUT)
            assert rval == 2000, f"Expected RVAL=2000, got {rval}"

            conn.send("D")


# ================================================================ #
#  2.  ai with offset: VAL = RVAL*2.0 + 100.0                      #
# ================================================================ #

@requires_cothread
class TestAiConvertOffset:
    """ai with ESLO=2.0, EOFF=100.0 → VAL = RVAL*2 + 100."""

    def test_offset_positive(self, analog_conversion_ioc):
        """set(50) → VAL = 50*2 + 100 = 200"""
        p = analog_conversion_ioc.pv_prefix
        with Listener(ADDRESS) as listener, \
                listener.accept() as conn:
            select_and_recv(conn, "R")

            _set_and_wait(conn, "AI-OFFSET", 50)
            val = caget(_pv(p, "AI-OFFSET"), timeout=TIMEOUT)
            assert val == pytest.approx(200.0, abs=1e-4)

            conn.send("D")

    def test_offset_zero_rval(self, analog_conversion_ioc):
        """set(0) → VAL = 0*2 + 100 = 100"""
        p = analog_conversion_ioc.pv_prefix
        with Listener(ADDRESS) as listener, \
                listener.accept() as conn:
            select_and_recv(conn, "R")

            _set_and_wait(conn, "AI-OFFSET", 0)
            val = caget(_pv(p, "AI-OFFSET"), timeout=TIMEOUT)
            assert val == pytest.approx(100.0, abs=1e-4)

            conn.send("D")


# ================================================================ #
#  3.  ai with convert=False (default): unchanged behavior          #
# ================================================================ #

@requires_cothread
class TestAiNoConvert:
    """ai without convert — default NO_CONVERT path."""

    def test_val_set_directly(self, analog_conversion_ioc):
        """set(3.14) writes VAL directly, no RVAL conversion."""
        p = analog_conversion_ioc.pv_prefix
        with Listener(ADDRESS) as listener, \
                listener.accept() as conn:
            select_and_recv(conn, "R")

            _set_and_wait(conn, "AI-NOCONV", 3.14)
            val = caget(_pv(p, "AI-NOCONV"), timeout=TIMEOUT)
            assert val == pytest.approx(3.14, abs=0.001)

            conn.send("D")


# ================================================================ #
#  4.  ai with SMOO (smoothing filter)                              #
# ================================================================ #

@requires_cothread
class TestAiSmoothing:
    """ai with SMOO=0.5:  VAL = new*0.5 + old*0.5."""

    def test_smoothing_ramp(self, analog_conversion_ioc):
        """With SMOO=0.5, ESLO=1.0, initial VAL=0:
        first  set(1000): dval=1000 → VAL = 1000*0.5 + 0*0.5   = 500
        second set(1000): dval=1000 → VAL = 1000*0.5 + 500*0.5 = 750
        third  set(0):    dval=0    → VAL = 0*0.5    + 750*0.5 = 375
        """
        p = analog_conversion_ioc.pv_prefix
        with Listener(ADDRESS) as listener, \
                listener.accept() as conn:
            select_and_recv(conn, "R")

            # First set: smoothed from initial VAL=0
            _set_and_wait(conn, "AI-SMOO", 1000)
            val1 = caget(_pv(p, "AI-SMOO"), timeout=TIMEOUT)
            assert val1 == pytest.approx(500.0, abs=5.0), \
                f"First set: expected ~500, got {val1}"

            # Second set to same raw value
            _set_and_wait(conn, "AI-SMOO", 1000)
            val2 = caget(_pv(p, "AI-SMOO"), timeout=TIMEOUT)
            assert val2 == pytest.approx(750.0, abs=5.0), \
                f"Second set: expected ~750, got {val2}"

            # Third: step to 0
            _set_and_wait(conn, "AI-SMOO", 0)
            val3 = caget(_pv(p, "AI-SMOO"), timeout=TIMEOUT)
            assert val3 == pytest.approx(375.0, abs=5.0), \
                f"Third set: expected ~375, got {val3}"

            conn.send("D")


# ================================================================ #
#  5.  ao with convert=True: verify C converts VAL→RVAL             #
# ================================================================ #

@requires_cothread
class TestAoConvert:
    """ao with convert=True, LINR=SLOPE, ESLO=0.001."""

    def test_caput_val_converts_to_rval(self, analog_conversion_ioc):
        """caput VAL=5.0 → C converts → RVAL = (5.0 - EOFF) / ESLO ≈ 5000."""
        p = analog_conversion_ioc.pv_prefix
        with Listener(ADDRESS) as listener, \
                listener.accept() as conn:
            select_and_recv(conn, "R")

            caput(_pv(p, "AO-CONV"), 5.0,
                  timeout=TIMEOUT, wait=True)
            cothread.Sleep(0.5)
            rval = caget(_pv(p, "AO-CONV.RVAL"), timeout=TIMEOUT)
            assert rval == pytest.approx(5000, abs=2), \
                f"Expected RVAL≈5000, got {rval}"

            conn.send("D")


# ================================================================ #
#  6.  ao with convert=False (default): unchanged behavior           #
# ================================================================ #

@requires_cothread
class TestAoNoConvert:
    """ao without convert — default behavior."""

    def test_caput_val_unchanged(self, analog_conversion_ioc):
        """caput VAL=7.77 → VAL stays 7.77, no RVAL conversion."""
        p = analog_conversion_ioc.pv_prefix
        with Listener(ADDRESS) as listener, \
                listener.accept() as conn:
            select_and_recv(conn, "R")

            caput(_pv(p, "AO-NOCONV"), 7.77,
                  timeout=TIMEOUT, wait=True)
            cothread.Sleep(0.3)
            val = caget(_pv(p, "AO-NOCONV"), timeout=TIMEOUT)
            assert val == pytest.approx(7.77, abs=0.01)

            conn.send("D")


# ================================================================ #
#  7.  Runtime toggle of convert property                            #
# ================================================================ #

@requires_cothread
class TestConvertToggle:
    """Verify convert can be toggled at runtime."""

    def test_toggle_ai_convert(self, analog_conversion_ioc):
        """Start with convert=False, set eng value; toggle to True,
        set raw value; verify different behavior."""
        p = analog_conversion_ioc.pv_prefix
        with Listener(ADDRESS) as listener, \
                listener.accept() as conn:
            select_and_recv(conn, "R")

            # Confirm initial state: convert=False
            conn.send(("get_convert", "AI-TOGGLE"))
            assert conn.recv() == False

            # In no-convert mode, set(42.5) → VAL=42.5
            _set_and_wait(conn, "AI-TOGGLE", 42.5)
            val = caget(_pv(p, "AI-TOGGLE"), timeout=TIMEOUT)
            assert val == pytest.approx(42.5, abs=0.01), \
                f"No-convert: expected 42.5, got {val}"

            # Toggle to convert=True
            conn.send(("set_convert", "AI-TOGGLE", True))
            assert conn.recv() == "OK"

            conn.send(("get_convert", "AI-TOGGLE"))
            assert conn.recv() == True

            # Now set(1000) → RVAL=1000 → VAL = 1000*0.01 = 10.0
            _set_and_wait(conn, "AI-TOGGLE", 1000)
            val = caget(_pv(p, "AI-TOGGLE"), timeout=TIMEOUT)
            assert val == pytest.approx(10.0, abs=0.1), \
                f"Convert on: expected 10.0, got {val}"

            # Toggle back to convert=False
            conn.send(("set_convert", "AI-TOGGLE", False))
            assert conn.recv() == "OK"

            # set(55.5) → VAL=55.5 directly
            _set_and_wait(conn, "AI-TOGGLE", 55.5)
            val = caget(_pv(p, "AI-TOGGLE"), timeout=TIMEOUT)
            assert val == pytest.approx(55.5, abs=0.01), \
                f"Convert off again: expected 55.5, got {val}"

            conn.send("D")


# ================================================================ #
#  8.  Python-level get() / get(raw=True)                           #
# ================================================================ #

@requires_cothread
class TestGetRaw:
    """Verify the get(raw=True/False) Python API.

    get() returns what a CA/PVA client reads (engineering VAL).
    get(raw=True) on ai(convert=True) returns the last RVAL set().
    get(raw=True) on ao(convert=True) returns the C-computed RVAL.
    get(raw=True) on non-convert records equals get().
    """

    def test_ai_get_returns_converted_val(self, analog_conversion_ioc):
        """ai(convert=True): get() returns engineering VAL, not RVAL."""
        p = analog_conversion_ioc.pv_prefix
        with Listener(ADDRESS) as listener, \
                listener.accept() as conn:
            select_and_recv(conn, "R")

            # set(2000) → RVAL=2000, EPICS converts → VAL = 2000*0.001 = 2.0
            _set_and_wait(conn, "AI-CONV", 2000)
            conn.send(("get", "AI-CONV"))
            val = conn.recv()
            assert val == pytest.approx(2.0, abs=1e-4), \
                f"get() should return converted VAL≈2.0, got {val}"

            conn.send("D")

    def test_ai_get_raw_returns_rval(self, analog_conversion_ioc):
        """ai(convert=True): get(raw=True) returns the RVAL that was set."""
        p = analog_conversion_ioc.pv_prefix
        with Listener(ADDRESS) as listener, \
                listener.accept() as conn:
            select_and_recv(conn, "R")

            _set_and_wait(conn, "AI-CONV", 3000)
            conn.send(("get_raw", "AI-CONV"))
            raw_val = conn.recv()
            assert raw_val == pytest.approx(3000.0, abs=0.1), \
                f"get(raw=True) should return RVAL≈3000.0, got {raw_val}"

            conn.send("D")

    def test_ai_get_vs_get_raw_differ(self, analog_conversion_ioc):
        """ai(convert=True): get() != get(raw=True) after set() with ESLO!=1."""
        p = analog_conversion_ioc.pv_prefix
        with Listener(ADDRESS) as listener, \
                listener.accept() as conn:
            select_and_recv(conn, "R")

            _set_and_wait(conn, "AI-CONV", 5000)  # ESLO=0.001

            conn.send(("get", "AI-CONV"))
            eng = conn.recv()         # Should be 5.0

            conn.send(("get_raw", "AI-CONV"))
            raw = conn.recv()         # Should be 5000.0

            assert eng == pytest.approx(5.0, abs=1e-3), \
                f"get() expected 5.0, got {eng}"
            assert raw == pytest.approx(5000.0, abs=0.1), \
                f"get(raw=True) expected 5000.0, got {raw}"
            assert abs(eng - raw) > 100, \
                "get() and get(raw=True) should differ significantly"

            conn.send("D")

    def test_ai_noconv_get_raw_same_as_get(self, analog_conversion_ioc):
        """ai(convert=False): get(raw=True) is identical to get()."""
        p = analog_conversion_ioc.pv_prefix
        with Listener(ADDRESS) as listener, \
                listener.accept() as conn:
            select_and_recv(conn, "R")

            _set_and_wait(conn, "AI-NOCONV", 7.5)

            conn.send(("get", "AI-NOCONV"))
            val = conn.recv()

            conn.send(("get_raw", "AI-NOCONV"))
            raw = conn.recv()

            assert val == pytest.approx(7.5, abs=0.001)
            assert raw == pytest.approx(val, abs=1e-9), \
                "No-convert: get(raw=True) should equal get()"

            conn.send("D")

    def test_ao_get_raw_returns_rval(self, analog_conversion_ioc):
        """ao(convert=True): get(raw=True) returns RVAL after C converts VAL."""
        p = analog_conversion_ioc.pv_prefix
        with Listener(ADDRESS) as listener, \
                listener.accept() as conn:
            select_and_recv(conn, "R")

            # caput VAL=3.0 → C ao converts → RVAL = (3.0-0) / 0.001 = 3000
            caput(_pv(p, "AO-CONV"), 3.0,
                  timeout=TIMEOUT, wait=True)
            cothread.Sleep(0.5)

            conn.send(("get_raw", "AO-CONV"))
            rval = conn.recv()
            assert rval == pytest.approx(3000, abs=2), \
                f"ao.get(raw=True) expected RVAL≈3000, got {rval}"

            conn.send("D")

    def test_ao_noconv_get_raw_same_as_get(self, analog_conversion_ioc):
        """ao(convert=False): get(raw=True) is identical to get()."""
        p = analog_conversion_ioc.pv_prefix
        with Listener(ADDRESS) as listener, \
                listener.accept() as conn:
            select_and_recv(conn, "R")

            caput(_pv(p, "AO-NOCONV"), 4.2,
                  timeout=TIMEOUT, wait=True)
            cothread.Sleep(0.3)

            conn.send(("get", "AO-NOCONV"))
            val = conn.recv()

            conn.send(("get_raw", "AO-NOCONV"))
            raw = conn.recv()

            assert val == pytest.approx(4.2, abs=0.01)
            assert raw == pytest.approx(val, abs=1e-9), \
                "No-convert: ao.get(raw=True) should equal ao.get()"

            conn.send("D")


# ================================================================ #
#  9.  egu_to_raw — inverse conversion helper                       #
# ================================================================ #

@requires_cothread
class TestEguToRaw:
    """Verify ai.egu_to_raw() inverts the EPICS conversion chain.

    Forward chain (LINR=SLOPE):
        VAL = ((RVAL + ROFF) * ASLO + AOFF) * ESLO + EOFF

    egu_to_raw(x) returns the RVAL such that set(RVAL) → VAL ≈ x.
    egu_to_raw(x, ignore_operator_offset=True) excludes EOFF from
    the inversion so the operator's trim still applies on top.
    """

    def test_basic_slope_no_offset(self, analog_conversion_ioc):
        """AI-CONV: ESLO=0.001, EOFF=0.
        egu_to_raw(1.0) should return 1000.
        """
        with Listener(ADDRESS) as listener, \
                listener.accept() as conn:
            select_and_recv(conn, "R")

            conn.send(("egu_to_raw", "AI-CONV", 1.0))
            rval = conn.recv()
            assert rval == 1000, f"Expected RVAL=1000, got {rval}"

            conn.send("D")

    def test_basic_slope_with_eoff(self, analog_conversion_ioc):
        """AI-OFFSET: ESLO=2.0, EOFF=100.0.
        egu_to_raw(200.0) → RVAL = (200 - 100) / 2 = 50.
        """
        with Listener(ADDRESS) as listener, \
                listener.accept() as conn:
            select_and_recv(conn, "R")

            conn.send(("egu_to_raw", "AI-OFFSET", 200.0))
            rval = conn.recv()
            assert rval == 50, f"Expected RVAL=50, got {rval}"

            conn.send("D")

    def test_round_trip_produces_target_val(self, analog_conversion_ioc):
        """set(egu_to_raw(target)) → get() ≈ target.
        Uses AI-OFFSET (ESLO=2.0, EOFF=100.0).
        """
        p = analog_conversion_ioc.pv_prefix
        with Listener(ADDRESS) as listener, \
                listener.accept() as conn:
            select_and_recv(conn, "R")

            target = 350.0   # arbitrary engineering value
            conn.send(("egu_to_raw", "AI-OFFSET", target))
            rval = conn.recv()           # (350-100)/2 = 125

            _set_and_wait(conn, "AI-OFFSET", rval)
            val = caget(_pv(p, "AI-OFFSET"), timeout=TIMEOUT)
            assert val == pytest.approx(target, abs=0.5), \
                f"Round-trip failed: expected {target}, got {val}"

            conn.send("D")

    def test_ignore_operator_offset_excludes_eoff(self, analog_conversion_ioc):
        """ignore_operator_offset=True: EOFF is excluded from the inverse,
        so the operator's EOFF still shifts the final VAL.

        AI-OFFSET: ESLO=2.0, EOFF=100.0.
        egu_to_raw(50.0, True) → RVAL = 50.0 / 2 = 25  (EOFF ignored)
        set(25) → VAL = 25*2 + 100 = 150  (operator EOFF still applies)
        """
        p = analog_conversion_ioc.pv_prefix
        with Listener(ADDRESS) as listener, \
                listener.accept() as conn:
            select_and_recv(conn, "R")

            conn.send(("egu_to_raw", "AI-OFFSET", 50.0, True))
            rval = conn.recv()
            assert rval == 25, f"Expected RVAL=25, got {rval}"

            _set_and_wait(conn, "AI-OFFSET", rval)
            val = caget(_pv(p, "AI-OFFSET"), timeout=TIMEOUT)
            # VAL = 25*2 + 100 = 150, not 50 — EOFF still applied
            assert val == pytest.approx(150.0, abs=0.5), \
                f"Expected VAL=150 (operator EOFF applied), got {val}"

            conn.send("D")

    def test_ignore_vs_full_inverse_differ(self, analog_conversion_ioc):
        """ignore_operator_offset=True and False return different RVALs
        when EOFF != 0.
        """
        with Listener(ADDRESS) as listener, \
                listener.accept() as conn:
            select_and_recv(conn, "R")

            conn.send(("egu_to_raw", "AI-OFFSET", 200.0, False))
            rval_full = conn.recv()

            conn.send(("egu_to_raw", "AI-OFFSET", 200.0, True))
            rval_ignored = conn.recv()

            assert rval_full != rval_ignored, \
                "Full and ignore-offset inverses should differ when EOFF != 0"
            assert rval_full == 50,  f"Full inverse: expected 50,  got {rval_full}"
            assert rval_ignored == 100, \
                f"Ignored-offset inverse: expected 100, got {rval_ignored}"

            conn.send("D")

    def test_negative_target_val(self, analog_conversion_ioc):
        """AI-CONV (ESLO=0.001, EOFF=0): egu_to_raw(-3.5) → -3500."""
        with Listener(ADDRESS) as listener, \
                listener.accept() as conn:
            select_and_recv(conn, "R")

            conn.send(("egu_to_raw", "AI-CONV", -3.5))
            rval = conn.recv()
            assert rval == -3500, f"Expected RVAL=-3500, got {rval}"

            conn.send("D")

    def test_raises_on_noconvert_record(self, analog_conversion_ioc):
        """egu_to_raw on a convert=False record must raise ValueError."""
        with Listener(ADDRESS) as listener, \
                listener.accept() as conn:
            select_and_recv(conn, "R")

            conn.send(("egu_to_raw", "AI-NOCONV", 1.0))
            result = conn.recv()
            assert isinstance(result, tuple) and result[0] == "ValueError", \
                f"Expected ValueError, got {result!r}"
            assert "convert=True" in result[1], \
                f"ValueError message should mention convert=True, got: {result[1]!r}"

            conn.send("D")
