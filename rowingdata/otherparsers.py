# pylint: disable=C0103, C0303
from __future__ import absolute_import
import numpy as np
import pandas as pd
from pandas import DataFrame
from lxml import objectify
from fitparse import FitFile
try:
    from . import tcxtools,gpxtools
    from .utils import totimestamp, geo_distance
except (ValueError,ImportError): # pragma: no cover
    import tcxtools,gpxtools
    from utils import totimestamp, geo_distance

import sys
if sys.version_info[0]<=2: # pragma: no cover
    pythonversion = 2
else:
    pythonversion = 3

import gzip
import arrow
import shutil
from datetime import datetime
from six.moves import range
import json

# import io
import io

NAMESPACE = 'http://www.garmin.com/xmlschemas/TrainingCenterDatabase/v2'

def strip_non_ascii(string):
    ''' Returns the string without non ASCII characters'''
    stripped = (c for c in string if 0 < ord(c) < 127)
    return ''.join(stripped)

def _standard_app_ids():
    """16-byte application ID of the Rowing Data Standard."""
    try:
        from .fitwrite import ROWINGDATA_APP_ID
    except (ValueError, ImportError):  # pragma: no cover
        from fitwrite import ROWINGDATA_APP_ID
    return ROWINGDATA_APP_ID


# FIT invalid ("no data") value per base type (standard §6.5): read as missing.
_FIT_INVALID_VALUES = {'UINT8': 255, 'UINT16': 65535, 'SINT16': 32767}


def _load_developer_field_spec():
    """Reverse map of the export spec: lowercase FIT field name -> definition.

    Built from rowingdata/data/fit_export_spec.json so that reading stays in
    step with writing when the registry changes upstream.
    """
    try:
        from . import fitwrite_spec
    except (ValueError, ImportError):  # pragma: no cover
        import fitwrite_spec
    raw = fitwrite_spec.load_fit_spec_raw()
    mapping = {}
    for entry in raw.get('developer_fields', []):
        columns = entry.get('df_columns') or []
        if not columns or entry.get('message_type') == 'session':
            continue
        mapping[str(entry['fit_name']).lower()] = {
            'column': columns[0],
            'units': entry.get('units') or '',
            'scale': entry.get('scale') or 1,
            'invalid': _FIT_INVALID_VALUES.get(entry.get('base_type')),
        }
    # Names the standard has since renamed. Files written against earlier drafts
    # still carry them, so they are read, but never written.
    renamed = (
        ('AverageDriveForceN', 'AverageDriveForce'),
        ('PeakDriveForceN', 'PeakDriveForce'),
    )
    for old, new in renamed:
        mapping[old.lower()] = dict(mapping[new.lower()])
    # EffectiveLength (mm) became EffectiveArc (deg); the two are not convertible
    # into each other, so an old file's length keeps its own column, in metres.
    for suffix in ('', 'Port', 'Starboard'):
        column = 'effectiveLength' + ('_' + suffix.lower() if suffix else '')
        mapping['effectivelength' + suffix.lower()] = {
            'column': column, 'units': 'mm', 'scale': 1, 'invalid': 65535,
        }
    return mapping


_DEVELOPER_FIELD_SPEC = None


def _developer_field_spec():
    global _DEVELOPER_FIELD_SPEC
    if _DEVELOPER_FIELD_SPEC is None:
        try:
            _DEVELOPER_FIELD_SPEC = _load_developer_field_spec()
        except (FileNotFoundError, OSError, ValueError, KeyError, ImportError):  # pragma: no cover
            _DEVELOPER_FIELD_SPEC = {}
    return _DEVELOPER_FIELD_SPEC


def _app_id_bytes(value):
    """FIT application_id as bytes; fitparse may hand back a list of ints."""
    if value is None:
        return b''
    if isinstance(value, bytes):
        return value
    if isinstance(value, (list, tuple)):
        try:
            return bytes(bytearray(int(x) & 0xFF for x in value))
        except (TypeError, ValueError):  # pragma: no cover
            return b''
    try:  # pragma: no cover
        return bytes(value)
    except (TypeError, ValueError):
        return b''


def tofloat(x):
    try:
        return float(x)
    except ValueError: # pragma: no cover
        return np.nan

class ExcelTemplate(object):
    def __init__(self,readfile): # pragma: no cover
        self.readfile = readfile
        xls_f = pd.ExcelFile(self.readfile)
        self.xls_df = xls_f.parse('workout')

        self.df = pd.DataFrame()
        now = datetime.utcnow()
        unixnow = arrow.get(now).timestamp
        time = 0
        totdistance = 0

        for nr,row in self.xls_df.iterrows():
            duration = row['Interval Time']
            #duration = datetime.strptime(durationstring,"%M:%S.%f")
            try:
                seconds = 60*duration.minute+duration.second+duration.microsecond/1.e6
            except AttributeError:
                seconds = 0
            if seconds:
                spm = row['SPM']
                if spm == np.nan:
                    spm = 10.
                deltat = 60./spm
                aantal = max(2,int(seconds/deltat)+1)
                time_list = time+np.arange(aantal)*deltat
                distance = row['Interval Distance']
                deltad = distance/float(aantal-1)
                d_list = np.arange(aantal)*deltad

                velo = distance/float(seconds)
                pace = 500./velo

                data = pd.DataFrame({
                    'time':time_list,
                    'distance':d_list,
                    'hr':row['Avg HR'],
                    'spm':spm,
                    'pace':pace,
                    'velo':velo,
                    'type':4,
                    ' lapIdx':nr
                })



                self.df = self.df.append(data)
                time += seconds
                totdistance = distance
            if row['Rest Time'] != np.nan:
                try:
                    restseconds = 60.*row['Rest Time'].minute
                    restseconds += row['Rest Time'].second
                    restseconds += row['Rest Time'].microsecond/1.0e6
                except AttributeError:
                    restseconds = 0

                if restseconds:
                    restdistance = row['Rest Distance']
                    deltat = 60./spm
                    aantal = int(restseconds/deltat)
                    time_list = time+np.arange(aantal)*deltat
                    try:
                        deltad = restdistance/float(aantal)
                    except ZeroDivisionError:
                        deltad = 0
                    d_list = totdistance+np.arange(aantal)*deltad

                    if restseconds:
                        try:
                            velo = restdistance/restseconds
                            pace = 500./velo
                        except ZeroDivisionError:
                            velo = 0
                            pace = 0
                    else:
                        velo = 0
                        pace = 0

                    data = pd.DataFrame({
                        'time':time_list,
                        'distance':d_list,
                        'pace':pace,
                        'velo':velo,
                        ' lapIdx':nr,
                        'type':3,
                    })

                    self.df = self.df.append(data)
                    time += restseconds
                    totdistance += restdistance

        try:
            self.df['TimeStamp (sec)'] = unixnow+self.df['time']
        except TypeError:
            self.df['TimeStamp (sec)'] = self.df['time']
        self.df['power'] = 2.8*self.df['velo']**3
        mapping = {
            'time': ' ElapsedTime (sec)',
            'distance': ' Horizontal (meters)',
            'hr': ' HRCur (bpm)',
            'spm': ' Cadence (stokes/min)',
            'power': ' Power (watts)',
            }

        self.df.rename(columns = mapping, inplace=True)

    def write_csv(self, *args, **kwargs): # pragma: no cover
        isgzip = kwargs.pop('gzip', False)
        writeFile = args[0]

        data = self.df

        if isgzip:
            return data.to_csv(writeFile + '.gz', index_label='index',
                               compression='gzip')
        else:
            return data.to_csv(writeFile, index_label='index')

def fitsummarydata(*args, **kwargs): # pragma: no cover
    from warnings import warn
    warn("fitsummarydata was renamed to FitSummaryData")
    return FitSummaryData(*args, **kwargs)


class FitSummaryData(object):

    def __init__(self, readfile):
        self.readfile = readfile
        self.fitfile = FitFile(readfile, check_crc=False)
        self.records = self.fitfile.messages

        self.FIT_SPORT_MAP = {
            "rowing": "water",
            "running": "Run",
            "cycling": "bike",
            "swimming": "Swim",
            "other": "other",
        }

        
        recorddicts = []
        lapdict = []
        lapcounter = 0
        for record in self.records:
            if record.name ==  'record':
                values = record.get_values()
                values['lapid'] = lapcounter
                recorddicts.append(values)
            if record.name == 'lap':
                lapcounter += 1
                values = record.get_values()
                values['lapid'] = lapcounter
                lapdict.append(values)
            if record.name == 'file_id':
                values = record.get_values()
                try:
                    self.product_name = values['product_name']
                except KeyError: # pragma: no cover
                    self.product_name = 'Unknown'
            if record.name == 'sport':
                values = record.get_values()
                try:
                    self.sport = self.FIT_SPORT_MAP[values['sport']]
                except KeyError:
                    self.sport = 'water'

        self.df = pd.DataFrame(recorddicts)
        self.lapdf = pd.DataFrame(lapdict)

        self.summarytext = 'Work Details\n'


    def setsummary(self, separator="|"):
        lapcount = 0
        self.summarytext += "#-{sep}SDist{sep}-Split-{sep}-SPace-{sep}-SPM-{sep}-Pwr-{sep}AvgHR{sep}MaxHR{sep}DPS-\n".format(
            sep=separator
            )

        totaldistance = 0
        totaltime = 0

        dfgrouped = self.df.groupby('lapid')
        for lapcount,group in dfgrouped:
            try:
                intdist = int(
                    (self.lapdf[self.lapdf['lapid']==lapcount+1]['total_distance']).iloc[0]
                )
            except IndexError: # pragma: no cover
                intdist = 1
            if np.isnan(intdist): # pragma: no cover
                intdist = 1
            else:
                intdist = int(intdist)
            timestamps = group['timestamp'].apply(totimestamp)
            try:
                inttime = self.lapdf[self.lapdf['lapid']==lapcount+1][
                    'total_elapsed_time'
                ]
            except KeyError:
                # calculate inttime from total_timer_time
                inttime = self.lapdf[self.lapdf['lapid']==lapcount+1][
                    'total_timer_time'
                ]
            try:
                inttime = float(inttime.iloc[0])
            except IndexError: # pragma: no cover
                inttime = 0
            try:
                intpower = int(group['power'].mean())
            except KeyError:
                intpower = 0
            lapmin = int(inttime/60)
            lapsec = int(int(10*(inttime-lapmin*60.))/10.)
            try:
                intvelo = group['enhanced_speed'].mean()
                intpace = 500./intvelo
            except KeyError: # pragma: no cover
                try:
                    intvelo = group['speed'].mean()
                    intpace = 500./intvelo
                except KeyError:
                    try:
                        intvelo = group['enhanced_avg_speed'].mean()
                        intpace = 500./intvelo
                    except KeyError: # pragma: no cover
                        intvelo = 0
                        intpace = 0

            pacemin = int(intpace/60)
            pacesec = int(10*(intpace-pacemin*60.))/10.
            pacestring = str(pacemin)+":"+str(pacesec)
            intspm = group['cadence'].mean()
            inthr = int(group['heart_rate'].mean())
            intmaxhr = int(group['heart_rate'].max())
            strokecount = intspm*inttime/60.
            try:
                intdps = intdist/float(strokecount)
            except ZeroDivisionError: # pragma: no cover
                intdps = 0.0

            summarystring = "{nr:0>2}{sep}{intdist:0>5d}{sep}".format(
                nr=lapcount+1,
                sep=separator,
                intdist=intdist
            )

            summarystring += " {lapmin:0>2}:{lapsec:0>2} {sep}".format(
                lapmin=lapmin,
                lapsec=lapsec,
                sep=separator,
            )

            summarystring += "{pacemin:0>2}:{pacesec:0>3.1f}".format(
                pacemin=pacemin,
                pacesec=pacesec,
            )

            summarystring += "{sep} {intspm:0>4.1f}{sep}".format(
                intspm=intspm,
                sep=separator
            )

            summarystring += " {intpower:0>3d} {sep}".format(
                intpower=intpower,
                sep=separator
            )

            summarystring += " {inthr:0>3d} {sep}".format(
                inthr=inthr,
                sep=separator
            )

            summarystring += " {intmaxhr:0>3d} {sep}".format(
                intmaxhr=intmaxhr,
                sep=separator
            )

            summarystring += " {dps:0>3.1f}".format(
                dps=intdps
            )

            summarystring += "\n"
            self.summarytext += summarystring

        # add total summary
        try:
            overallvelo = self.df['enhanced_speed'].mean()
        except KeyError: # pragma: no cover
            overallvelo = self.df['speed'].mean()

        timestamps = self.df['timestamp'].apply(totimestamp)
        totaltime = timestamps.max()-timestamps.min()

        overallpace = 500./overallvelo

        minutes = int(overallpace/60)
        sec = int(10*(overallpace-minutes*60.))/10.
        pacestring = str(minutes)+":"+str(sec)

        totmin = int(totaltime/60)
        totsec = int(int(10*(totaltime-totmin*60.))/10.)

        avghr = self.df['heart_rate'].mean()
        grandmaxhr = self.df['heart_rate'].max()
        try:
            avgpower = self.df['power'].mean()
        except KeyError:
            avgpower = 0
        try:
            avgspm = self.df['cadence'].mean()
        except KeyError: # pragma: no cover
            avgspm = 0
        totaldistance = self.df['distance'].max()-self.df['distance'].min()
        if np.isnan(totaldistance): # pragma: no cover
            totaldistance = 1

        strokecount = avgspm*totaltime/60.
        try:
            avgdps = totaldistance/strokecount
        except ZeroDivisionError: # pragma: no cover
            avgdps = 0


        summarystring = "Workout Summary\n"
        summarystring += "--{sep}{totaldistance:0>5}{sep}".format(
            totaldistance=int(totaldistance),
            sep=separator
            )

        summarystring += " {totmin:0>2}:{totsec:0>2} {sep} ".format(
            totmin=totmin,
            totsec=totsec,
            sep=separator,
            )

        summarystring += pacestring+separator

        summarystring += " {avgspm:0>4.1f}{sep}".format(
            sep=separator,
            avgspm=avgspm
            )

        summarystring += " {avgpower:0>3} {sep}".format(
            sep=separator,
            avgpower=int(avgpower)
            )

        summarystring += " {avghr:0>3} {sep} {grandmaxhr:0>3} {sep}".format(
            avghr=int(avghr),
            grandmaxhr=int(grandmaxhr),
            sep=separator
            )

        summarystring += " {avgdps:0>3.1f}".format(
            avgdps=avgdps
            )

        self.summarytext += summarystring


# FIT ``intensity`` enum (standard §5.1) -> rowingdata WorkoutState (Concept2 PM codes).
# Active, Warmup, Cooldown, Recovery and Other are rowing: 1. Rest: 3. Interval: 5.
_INTENSITY_NAMES = ('active', 'rest', 'warmup', 'cooldown', 'recovery', 'interval', 'other')
_INTENSITY_TO_WORKOUT_STATE = {0: 1, 1: 3, 2: 1, 3: 1, 4: 1, 5: 5, 6: 1}


def _fit_intensity_to_workout_state(value):
    """Map a FIT intensity (name or number) to a rowingdata WorkoutState.

    Unknown values are read as Other (standard §5.1); None stays None.
    """
    if value is None:
        return None
    if isinstance(value, str):
        key = value.strip().lower()
        number = _INTENSITY_NAMES.index(key) if key in _INTENSITY_NAMES else 6
    else:
        try:
            if np.isnan(value):
                return None
            number = int(value)
        except (TypeError, ValueError):
            return None
    return _INTENSITY_TO_WORKOUT_STATE.get(number, _INTENSITY_TO_WORKOUT_STATE[6])


def _fit_collect_sorted_lap_start_seconds(messages):
    """
    From fitparse messages in file order, collect Lap message start times (seconds since epoch).
    Uses start_time, else timestamp. Returns None if no valid lap times (caller uses all lapIdx 0).
    """
    laps = _fit_collect_sorted_laps(messages)
    return None if laps is None else laps[0]


def _fit_collect_sorted_laps(messages):
    """
    Like _fit_collect_sorted_lap_start_seconds, but also returns each lap's intensity
    as a rowingdata WorkoutState (None when the lap has no intensity), in the same
    order. Returns (starts, workout_states) or None.
    """
    lap_entries = []
    for msg in messages:
        if msg.name != 'lap':
            continue
        v = msg.get_values()
        st = v.get('start_time')
        if st is None:
            st = v.get('timestamp')
        if st is None:
            continue
        mi = v.get('message_index')
        if mi is None:
            mi = len(lap_entries)
        try:
            sec = totimestamp(st)
        except (TypeError, AttributeError, ValueError, OverflowError):
            continue
        lap_entries.append((sec, mi, _fit_intensity_to_workout_state(v.get('intensity'))))
    if not lap_entries:
        return None
    lap_entries.sort(key=lambda x: (x[0], x[1]))
    return (np.array([x[0] for x in lap_entries], dtype=np.float64),
            [x[2] for x in lap_entries])


def _fit_lap_index_from_record_times(record_times_sec, lap_starts_sec):
    """
    Assign lap index = last lap index whose start time <= record time (0 = first lap).
    lap_starts_sec must be sorted ascending non-empty.
    """
    n = len(record_times_sec)
    out = np.zeros(n, dtype=np.int32)
    if lap_starts_sec is None or len(lap_starts_sec) == 0:
        return out
    rt = np.asarray(record_times_sec, dtype=np.float64)
    # NaN times: leave lapIdx 0
    valid = np.isfinite(rt)
    if not valid.any():
        return out
    idx = np.searchsorted(lap_starts_sec, rt, side='right') - 1
    idx = np.clip(idx, 0, len(lap_starts_sec) - 1)
    idx = np.where(valid, idx, 0)
    return idx


def _fit_collect_developer_field_scales(messages):
    """Map lowercase FIT developer field name -> scale from field_description messages."""
    scales = {}
    for msg in messages:
        if msg.name != 'field_description':
            continue
        row = {f.name: f.value for f in msg}
        name = row.get('field_name')
        if not name:
            continue
        scale = row.get('scale', 1)
        try:
            scale = float(scale)
        except (TypeError, ValueError):
            scale = 1.0
        scales[str(name).lower()] = scale
    return scales


def _fit_serialize_array_value(values, scale=1.0):
    """
    Convert a multi-sample FIT developer field to RP3/Quiske parenthesized CSV text
    in physical units (divide encoded samples by field scale when scale != 1).
    """
    if not isinstance(values, (list, tuple, np.ndarray)):
        return values
    if len(values) <= 1:
        return values
    scale = float(scale) if scale else 1.0
    parts = []
    for x in values:
        try:
            physical = float(x) / scale if scale != 1.0 else float(x)
        except (TypeError, ValueError):
            continue
        rounded = round(physical)
        if abs(physical - rounded) < 1e-9:
            parts.append(str(int(rounded)))
        else:
            parts.append(str(physical))
    return '(' + ','.join(parts) + ')'


def _fit_normalize_record_values(record_values, field_scales_by_fit_name):
    """Serialize multi-value developer fields before building the DataFrame."""
    out = dict(record_values)
    for key, val in list(out.items()):
        key_l = str(key).lower()
        if isinstance(val, (list, tuple, np.ndarray)) and len(val) > 1:
            scale = field_scales_by_fit_name.get(key_l, 1.0)
            out[key] = _fit_serialize_array_value(val, scale=scale)
    return out


class FITParser(object):

    # change below so readfile can be a bytes stream
    def __init__(self, source):
        if isinstance(source, str):
            readfile = source

            extension = readfile[-3:].lower()
            if extension == '.gz':
                newfile = readfile[-3:]
                with gzip.open(readfile,'rb') as f_in, open(newfile,'wb') as f_out:
                    shutil.copyfileobj(f_in, f_out)
                    self.readfile = newfile
            else:
                self.readfile = readfile

            with open(self.readfile,'rb') as f:
                self.stream = io.BytesIO(f.read())

        elif isinstance(source, io.BytesIO):
            self.stream = source
            self.readfile = ''


        self.fitfile = FitFile(self.stream, check_crc=False)

        self.records = self.fitfile.messages

        field_scales = _fit_collect_developer_field_scales(self.records)

        recorddicts = []
        for record in self.records:
            if record.name == 'record':
                recorddicts.append(
                    _fit_normalize_record_values(record.get_values(), field_scales)
                )

        laps = _fit_collect_sorted_laps(self.records)
        lap_starts = laps[0] if laps is not None else None
        lap_states = laps[1] if laps is not None else []
        if lap_starts is not None and len(lap_starts) > 0:
            ts_list = []
            for v in recorddicts:
                ts = v.get('timestamp')
                try:
                    ts_list.append(totimestamp(ts))
                except (TypeError, AttributeError, ValueError, OverflowError):
                    ts_list.append(np.nan)
            lap_ids = _fit_lap_index_from_record_times(np.array(ts_list, dtype=np.float64), lap_starts)
            for i, v in enumerate(recorddicts):
                v['lapid'] = int(lap_ids[i])
                # Lap intensity wins over a record's WorkoutState (standard §5.1)
                if lap_states[lap_ids[i]] is not None:
                    v['lapworkoutstate'] = lap_states[lap_ids[i]]
        else:
            for v in recorddicts:
                v['lapid'] = 0

        self.df = pd.DataFrame(recorddicts)
        if self.df.empty:
            raise ValueError("No records found in FIT file")

        # columns to lowercase - this should be easier
        self.df.columns = [strip_non_ascii(x) for x in self.df.columns]
        self.df.columns = [x.encode('ascii','ignore') for x in self.df.columns]
        if pythonversion == 3:
            #        self.df.columns = [str(x) for x in self.df.columns]
            self.df.columns = [x.decode('ascii') for x in self.df.columns]

        self.df.rename(columns = str.lower,inplace=True)


        # check column dimensions

        for c in self.df.columns:
            x = self.df[c]
            if len(x.shape)>1: # pragma: no cover
                newdf = pd.DataFrame({
                    c: x.iloc[:,0].values
                    })
                self.df.drop(labels=c,axis=1,inplace=True)
                self.df[c] = newdf[c]

        try:
            latitude = self.df['position_lat']*(180./2**31)
            longitude = self.df['position_long']*(180./2**31)
        except KeyError: # pragma: no cover
            # no coordinates
            latitude = 0
            longitude = 0

        try:
            distance = self.df['distance']
        except KeyError: # pragma: no cover
            distance = pd.Series(np.zeros(len(self.df)))

        self.df['position_lat'] = latitude
        self.df['position_long'] = longitude


        if pd.isnull(distance).all():
            dist2 = np.zeros(len(distance))
            for i in range(len(distance)-1):
                res = geo_distance(
                    latitude[i],
                    longitude[i],
                    latitude[i+1],
                    longitude[i+1]
                )
                deltal = 1000.*res[0]
                dist2[i+1] = dist2[i]+deltal
            self.df['distance'] = dist2

        try:
            velo = self.df['enhanced_speed']
        except KeyError: # pragma: no cover
            try:
                velo = self.df['speed']
            except KeyError:
                velo = pd.Series(np.zeros(len(self.df)))

        try:
            if velo.mean() >= 1000: # pragma: no cover
                velo = velo/1000.
        except TypeError: # pragma: no cover
            pass


        try:
            timestamps = self.df['timestamp'].apply(totimestamp)
        except AttributeError: # pragma: no cover
            pass

        try:
            pace = 500./velo
        except TypeError: # pragma: no cover
            pace = pd.Series(np.zeros(len(self.df)))
        elapsed_time = timestamps-timestamps.values[0]

        self.df['TimeStamp (sec)'] = timestamps
        self.df[' Stroke500mPace (sec/500m)'] = pace
        self.df[' ElapsedTime (sec)'] = elapsed_time

        # Stroke rate: native cadence256 (fractional spm) when present, else integer
        # cadence (standard §3.1). fractional_cadence is no longer written, but older
        # files carry it, so it still refines the integer cadence.
        if 'cadence256' in self.df.columns and self.df['cadence256'].notna().any():
            cad256 = pd.to_numeric(self.df['cadence256'], errors='coerce')
            if 'cadence' in self.df.columns:
                cad256 = cad256.fillna(pd.to_numeric(self.df['cadence'], errors='coerce'))
            self.df['cadence'] = cad256
        else:
            try:
                self.df['cadence'] = self.df['cadence'] + self.df['fractional_cadence']
            except KeyError: # pragma: no cover
                pass

        hrname = 'heart_rate'
        spmname = 'cadence'

        if 'heart rate' in self.df.columns: # pragma: no cover
            hrname = 'heart rate'

        if 'stroke rate' in self.df.columns: # pragma: no cover
            spmname = 'stroke rate'

        newcolnames = {
            'power': ' Power (watts)',
            hrname: ' HRCur (bpm)',
            'position_long': ' longitude',
            'position_lat': ' latitude',
            spmname: ' Cadence (stokes/min)',
            'lapid': ' lapIdx',
            'distance': ' Horizontal (meters)',
            'total_cycles': ' Stroke Number',
            'cycle_length16': ' StrokeDistance (meters)',  # native FIT field for stroke distance
            'handleforcecurve': 'curve_data',
            'boatacceleratorcurve': 'boat accelerator curve',
            'oaranglevelocitycurve': 'oar angle velocity curve',
            'seatcurve': 'seat curve',
            }

        # fitparse's profile lacks Record field 87 (cycle_length16, UINT16, scale 100, m)
        # and returns it raw as ``unknown_87``.
        if 'unknown_87' in self.df.columns and 'cycle_length16' not in self.df.columns:
            self.df['cycle_length16'] = pd.to_numeric(
                self.df['unknown_87'], errors='coerce').mask(lambda v: v == 65535) / 100.0
            self.df.drop(columns=['unknown_87'], inplace=True)

        self.df.rename(columns=newcolnames,inplace=True)
        self._map_standard_developer_fields()
        self._apply_timestamp_ms()
        self._apply_lap_intensity()

        # timestamp
        # distance
        # pace
        # elapsedtime

    def _protocol_version(self):
        """application_version of the standard's DeveloperDataId, or None when absent.

        Files written before protocol version 1 do not carry it (standard §1.5).
        """
        standard_id = _standard_app_ids()
        try:
            for msg in self.fitfile.get_messages('developer_data_id'):
                if _app_id_bytes(msg.get_value('application_id')) == standard_id:
                    version = msg.get_value('application_version')
                    return None if version is None else int(version)
        except (ValueError, AttributeError, TypeError):  # pragma: no cover
            pass
        return None

    def _apply_timestamp_ms(self):
        """Add TimestampMs (record field 97) to the whole-second record time (§5.1).

        Values of 1000 and above are invalid and read as missing; a missing value
        leaves the record at its whole second. Elapsed time is recomputed.
        """
        column = ' TimestampMs (ms)'
        if column not in self.df.columns:
            return
        ms = pd.to_numeric(self.df[column], errors='coerce')
        ms = ms.where((ms >= 0) & (ms < 1000)).fillna(0.0)
        timestamps = self.df['TimeStamp (sec)'] + ms.values / 1000.0
        self.df['TimeStamp (sec)'] = timestamps
        self.df[' ElapsedTime (sec)'] = timestamps - timestamps.values[0]
        self.df.drop(columns=[column], inplace=True)

    def _apply_lap_intensity(self):
        """Resolve WorkoutState: lap intensity wins; FIT intensity values -> rowingdata codes."""
        if ' WorkoutState' in self.df.columns and (self._protocol_version() or 0) >= 1:
            states = pd.to_numeric(self.df[' WorkoutState'], errors='coerce')
            self.df[' WorkoutState'] = [
                _fit_intensity_to_workout_state(x) for x in states
            ]
        if 'lapworkoutstate' in self.df.columns:
            lap_state = pd.to_numeric(self.df['lapworkoutstate'], errors='coerce')
            if ' WorkoutState' in self.df.columns:
                lap_state = lap_state.fillna(
                    pd.to_numeric(self.df[' WorkoutState'], errors='coerce'))
            self.df[' WorkoutState'] = lap_state
            self.df.drop(columns=['lapworkoutstate'], inplace=True)

    def _standard_developer_fields(self):
        """Fields written under the standard application ID: name -> file scale.

        Foreign application IDs (including our private in-stroke namespace) are
        ignored, so another vendor's field 0 is never read as DriveLength. Files
        from rowingdata 3.7.3 and earlier used a 10-byte ``rowingdata``
        application ID and metre-scaled DriveLength; those are reported
        separately so their older scaling can be honoured.
        """
        standard_id = _standard_app_ids()
        index_to_app = {}
        try:
            for msg in self.fitfile.get_messages('developer_data_id'):
                index_to_app[msg.get_value('developer_data_index')] = _app_id_bytes(
                    msg.get_value('application_id')
                )
        except (ValueError, AttributeError, TypeError):  # pragma: no cover
            return {}, {}

        standard, legacy = {}, {}
        try:
            for msg in self.fitfile.get_messages('field_description'):
                name = msg.get_value('field_name')
                if isinstance(name, list):
                    name = name[0] if name else ''
                app = index_to_app.get(msg.get_value('developer_data_index'), b'')
                scale = msg.get_value('scale')
                if app == standard_id:
                    standard[str(name).lower()] = scale
                elif app.rstrip(b'\x00') == b'rowingdata':
                    legacy[str(name).lower()] = scale
        except (ValueError, AttributeError, TypeError):  # pragma: no cover
            return standard, legacy
        return standard, legacy

    def _map_standard_developer_fields(self):
        """Rename standard developer fields to rowingdata CSV columns.

        fitparse does not apply developer-field scales, so the raw integers are
        divided here. The scale in the file wins when present; the spec scale is
        the fallback for files that do not carry one.
        """
        spec = _developer_field_spec()
        if not spec:  # pragma: no cover
            return
        standard, legacy = self._standard_developer_fields()
        if not standard and not legacy:
            return

        for source in list(self.df.columns):
            key = str(source).lower()
            definition = spec.get(key)
            if definition is None:
                continue
            is_standard = key in standard
            if not is_standard and key not in legacy:
                continue
            file_scale = standard.get(key) if is_standard else legacy.get(key)
            scale = file_scale if file_scale else definition['scale']
            values = pd.to_numeric(self.df[source], errors='coerce')
            if definition.get('invalid') is not None:
                values = values.mask(values == definition['invalid'])
            if scale and scale != 1:
                values = values / float(scale)
            # Pre-UUID files carried lengths in metres already.
            if definition['units'] == 'mm' and is_standard:
                values = values / 1000.0
            target = definition['column']
            if target == source:
                self.df[source] = values
                continue
            self.df[target] = values
            self.df.drop(columns=[source], inplace=True)

    def write_csv(self, writefile="fit_o.csv", gzip=False):

        if gzip: # pragma: no cover
            return self.df.to_csv(writefile+'.gz', index_label='index',
                                  compression='gzip')
        else:
            return self.df.to_csv(writefile, index_label='index')

class JSONParser(object): # pragma: no cover
    def __init__(self, json_file):
        df = pd.DataFrame()
        with open(json_file,'r') as f:
            data = json.load(f)

        laps = data['laps']

        for lap in laps:
            points = lap['points']
            ldf = pd.DataFrame.from_records(points)
            df=df.append(ldf,ignore_index=True)


        self.df = df

        newcolnames = {
            'time':'TimeStamp (sec)',
            'hr':' HRCur (bpm)',
            }

        self.df.rename(columns=newcolnames,inplace=True)


    def write_csv(self,writefile="json_o.csv", gzip = False):
        if gzip:
            return self.df.to_csv(writefile+'.gz', index_label='index',compression='gzip')
        else:
            return self.df.to_csv(writefile, index_label='index')

class TCXParserTester(object): # pragma: no cover
    def __init__(self, tcx_file):
        tree = objectify.parse(tcx_file)
        self.root = tree.getroot()
        self.activity = self.root.Activities.Activity

        # need to select only trackpoints with Cadence, Distance,
        # Time & HR data
        self.selectionstring = '//ns:Trackpoint[descendant::ns:HeartRateBpm]'
        self.selectionstring += '[descendant::ns:Cadence]'
        self.selectionstring += '[descendant::ns:DistanceMeters]'
        self.selectionstring += '[descendant::ns:Time]'


        self.hr_values = self.root.xpath(self.selectionstring
                                         +'//ns:HeartRateBpm/ns:Value',
                                         namespaces={'ns': NAMESPACE})



        self.distance_values = self.root.xpath(self.selectionstring
                                               +'/ns:DistanceMeters',
                                               namespaces={'ns': NAMESPACE})

        self.spm_values = self.root.xpath(self.selectionstring
                                          +'/ns:Cadence',
                                          namespaces={'ns': NAMESPACE})

    def getarray(self, str1, str2=''):
        selectionstring = self.selectionstring
        selectionstring = selectionstring+'//ns:'+str1
        if str2 != '':
            selectionstring = selectionstring+'/ns:'+str2

        the_array = self.root.xpath(selectionstring,
                                    namespaces={'ns': NAMESPACE})

        return the_array


class GPXParser(object): # pragma: no cover
    def __init__(self, gpx_file, *args, **kwargs):
        self.df = gpxtools.gpxtodf2(gpx_file)

    def write_csv(self, writefile='example.csv', window_size=5, gzip=False):
        data = self.df
        data = data.sort_values(by='TimeStamp (sec)', ascending=True)
        data = data.ffill()

        # drop all-zero columns
        for c in data.columns:
            if (data[c] == 0).any() and data[c].mean() == 0:
                data = data.drop(c, axis=1)
            if c == 'Position':
                data = data.drop(c, axis=1)
            if c == 'Extensions':
                data = data.drop(c, axis=1)

        if gzip:
            return data.to_csv(writefile+'.gz', index_label='index',
                               compression='gzip')
        else:
            return data.to_csv(writefile, index_label='index')

class TCXParser(object):
    def __init__(self, tcx_file, *args, **kwargs):
        if 'alternative' in kwargs: # pragma: no cover
            alternative = kwargs['alternative']
        else:
            alternative = False

        if alternative: # pragma: no cover
            self.df = tcxtools.tcxtodf(tcx_file)
        else:
            self.df = tcxtools.tcxtodf3(tcx_file)

        try:
            lat = self.df['latitude'].apply(tofloat).values
            longitude = self.df['longitude'].apply(tofloat).values
        except KeyError: # pragma: no cover
            self.df['latitude'] = 0
            self.df['longitude'] = 0
            lat = self.df['latitude'].apply(tofloat).values
            longitude = self.df['longitude'].apply(tofloat).values


        unixtimes = self.df['timestamp'].values
        try:
            spm = self.df['Cadence'].apply(tofloat).values
        except KeyError: # pragma: no cover
            try:
                spm = self.df['StrokeRate'].apply(tofloat).values
                self.df['Cadence'] = self.df['StrokeRate']
            except KeyError:
                try:
                    spm = 0.0*self.df['Speed'].apply(tofloat).values
                except KeyError:
                    spm = 0.0*unixtimes


        try:
            velo = self.df['Speed'].apply(tofloat)
            dist2 = self.df['DistanceMeters'].apply(tofloat)
            strokelength = velo*60./spm
        except KeyError: # pragma: no cover
            nr_rows = len(lat)
            dist2 = np.zeros(nr_rows)
            velo = np.zeros(nr_rows)
            strokelength = np.zeros(nr_rows)
            for i in range(nr_rows-1):
                res = geo_distance(lat[i], longitude[i], lat[i+1], longitude[i+1])
                deltal = 1000.*res[0]
                dist2[i+1] = dist2[i]+deltal
                try:
                    velo[i+1] = deltal/(1.0*(unixtimes[i+1]-unixtimes[i]))
                except ZeroDivisionError:
                    velo[i+1] = velo[i]
                if spm[i] != 0:
                    strokelength[i] = deltal*60/spm[i]
                else: # pragma: no cover
                    strokelength[i] = 0.

        try:
            power = self.df['Watts']
        except KeyError: # pragma: no cover
            try:
                power = self.df['ns3:Watts']
            except KeyError:
                power = 0*spm

            self.df['Watts'] = power

        p = 500./velo

        self.df[' Horizontal (meters)'] = dist2
        self.df[' StrokeDistance (meters)'] = strokelength
        self.df[' Stroke500mPace (sec/500m)'] = p

        # translate from standard TCX names to our naming convention
        self.columns = {
            'timestamp':'TimeStamp (sec)',
            'Cadence': ' Cadence (stokes/min)',
            'HeartRateBpm' : ' HRCur (bpm)',
            'Watts': ' Power (watts)',
            'lapid': ' lapIdx',
            'latitude': ' latitude',
            'longitude': ' longitude',
        }

        self.df.rename(columns=self.columns, inplace=True)

        cc = [value for key, value in self.columns.items()]

        for c in cc:
            if c != 'lapIdx':
                try:
                    self.df[c] = self.df[c].astype(float)
                except KeyError: # pragma: no cover
                    pass


    def write_csv(self, writefile='example.csv', window_size=5, gzip=False):
        data = self.df
        data = data.sort_values(by='TimeStamp (sec)', ascending=True)
        data = data.ffill()

        # drop all-zero columns
        for c in data.columns:
            if (data[c] == 0).any() and data[c].mean() == 0:
                data = data.drop(c, axis=1)
            if c == 'Position': # pragma: no cover
                data = data.drop(c, axis=1)
            if c == 'Extensions': # pragma: no cover
                data = data.drop(c, axis=1)

        if gzip: # pragma: no cover
            return data.to_csv(writefile+'.gz', index_label='index',
                               compression='gzip')
        else:
            return data.to_csv(writefile, index_label='index')
