"""Subprocess IOC for testing analog (ai/ao) RVAL<->VAL conversion.

Records created (all with SCAN='I/O Intr')
-------------------------------------------
AI-CONV       ai  convert=True, LINR=SLOPE, ESLO=0.001, EOFF=0.0
              (i.e. VAL = RVAL * 0.001)
AI-NOCONV     ai  convert=False (default), plain engineering-units.
AO-CONV       ao  convert=True, LINR=SLOPE, ESLO=0.001, EOFF=0.0
AO-NOCONV     ao  convert=False (default).
AI-SMOO       ai  convert=True, LINR=SLOPE, ESLO=1.0, SMOO=0.5
              (IIR smoothing:  VAL = new*0.5 + old*0.5)
AI-OFFSET     ai  convert=True, LINR=SLOPE, ESLO=2.0, EOFF=100.0
              (VAL = RVAL*2.0 + 100.0)
AI-TOGGLE     ai  convert=False initially, toggled at runtime to test
              mutable property.

Command protocol (multiprocessing Listener/Client)
---------------------------------------------------
  ("set", "AI-CONV", rval)           -> record.set(rval);  reply "OK"
  ("get", "AI-CONV")                 -> reply record.get()         (converted VAL)
  ("get_raw", "AI-CONV")             -> reply record.get(raw=True)  (stored RVAL float)
  ("caget", "AI-CONV")               -> reply caget(pv) via softioc.dbgf
  ("getfield", "AI-CONV", "RVAL")    -> reply softioc.dbgf(pv.RVAL)
  ("setfield", "AI-CONV", "ESLO", v) -> softioc.dbpf(pv.ESLO, str(v)); "OK"
  ("set_convert", "AI-TOGGLE", bool) -> record.convert = bool; reply "OK"
  ("get_convert", "AI-TOGGLE")       -> reply record.convert
  ("egu_to_raw", "AI-CONV", val)     -> reply record.egu_to_raw(val)
  ("egu_to_raw", "AI-CONV", val, T)  -> reply record.egu_to_raw(val, ignore_operator_offset=T)
  "D"                                -> shutdown
"""

import sys
from argparse import ArgumentParser
from multiprocessing.connection import Client

from softioc import softioc, builder, asyncio_dispatcher

from conftest import ADDRESS

if __name__ == "__main__":
    with Client(ADDRESS) as conn:
        parser = ArgumentParser()
        parser.add_argument(
            'prefix',
            help="The PV prefix for the records",
        )
        parsed_args = parser.parse_args()
        device_name = parsed_args.prefix
        builder.SetDeviceName(device_name)

        # -- ai with SLOPE conversion: VAL = RVAL * 0.001 --
        t_ai_conv = builder.aIn(
            "AI-CONV",
            initial_value=0,
            convert=True,
            LINR="SLOPE",
            ESLO=0.001,
            EOFF=0.0,
            PREC=6,
        )

        # -- ai without conversion (default behavior) --
        t_ai_noconv = builder.aIn(
            "AI-NOCONV",
            initial_value=0.0,
            PREC=3,
        )

        # -- ao with SLOPE conversion --
        t_ao_conv = builder.aOut(
            "AO-CONV",
            initial_value=0.0,
            convert=True,
            always_update=True,
            LINR="SLOPE",
            ESLO=0.001,
            EOFF=0.0,
            PREC=6,
        )

        # -- ao without conversion (default) --
        t_ao_noconv = builder.aOut(
            "AO-NOCONV",
            initial_value=0.0,
            always_update=True,
            PREC=3,
        )

        # -- ai with smoothing: SMOO=0.5, ESLO=1.0, convert=True --
        t_ai_smoo = builder.aIn(
            "AI-SMOO",
            initial_value=0,
            convert=True,
            LINR="SLOPE",
            ESLO=1.0,
            EOFF=0.0,
            SMOO=0.5,
            PREC=6,
        )

        # -- ai with offset: VAL = RVAL*2.0 + 100.0 --
        t_ai_offset = builder.aIn(
            "AI-OFFSET",
            initial_value=0,
            convert=True,
            LINR="SLOPE",
            ESLO=2.0,
            EOFF=100.0,
            PREC=6,
        )

        # -- ai for runtime toggle of convert property --
        t_ai_toggle = builder.aIn(
            "AI-TOGGLE",
            initial_value=0.0,
            LINR="SLOPE",
            ESLO=0.01,
            EOFF=0.0,
            PREC=6,
        )

        records = {
            "AI-CONV": t_ai_conv,
            "AI-NOCONV": t_ai_noconv,
            "AO-CONV": t_ao_conv,
            "AO-NOCONV": t_ao_noconv,
            "AI-SMOO": t_ai_smoo,
            "AI-OFFSET": t_ai_offset,
            "AI-TOGGLE": t_ai_toggle,
        }

        # ----- Boot the IOC -----
        dispatcher = asyncio_dispatcher.AsyncioDispatcher()
        builder.LoadDatabase()
        softioc.iocInit(dispatcher)

        conn.send("R")  # "Ready"

        # ----- Command loop -----
        while True:
            msg = conn.recv()
            if msg == "D":
                break
            elif isinstance(msg, tuple):
                cmd = msg[0]
                if cmd == "set":
                    _, rec_name, value = msg
                    records[rec_name].set(value)
                    conn.send("OK")
                elif cmd == "get":
                    _, rec_name = msg
                    conn.send(records[rec_name].get())
                elif cmd == "get_raw":
                    _, rec_name = msg
                    conn.send(records[rec_name].get(raw=True))
                elif cmd == "caget":
                    _, rec_name = msg
                    pv = f"{device_name}:{rec_name}"
                    conn.send(softioc.dbgf(pv))
                elif cmd == "getfield":
                    _, rec_name, field = msg
                    pv = f"{device_name}:{rec_name}.{field}"
                    conn.send(softioc.dbgf(pv))
                elif cmd == "setfield":
                    _, rec_name, field, value = msg
                    pv = f"{device_name}:{rec_name}.{field}"
                    softioc.dbpf(pv, str(value))
                    conn.send("OK")
                elif cmd == "set_convert":
                    _, rec_name, flag = msg
                    records[rec_name].convert = flag
                    conn.send("OK")
                elif cmd == "get_convert":
                    _, rec_name = msg
                    conn.send(records[rec_name].convert)
                elif cmd == "egu_to_raw":
                    rec_name = msg[1]
                    egu_val = msg[2]
                    ignore = msg[3] if len(msg) > 3 else False
                    try:
                        conn.send(records[rec_name].egu_to_raw(
                            egu_val, ignore_operator_offset=ignore))
                    except ValueError as exc:
                        conn.send(("ValueError", str(exc)))
                else:
                    conn.send("ERR")
            else:
                conn.send("ERR")

        sys.stdout.flush()
        sys.stderr.flush()
