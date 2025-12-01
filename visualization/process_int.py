"""Intermediate-file processing helpers.

Provides functions/classes to read Fortran-style intermediate files
and yield (array, header) tuples. This keeps file I/O and parsing
separate from plotting responsibilities.
"""
from __future__ import annotations

from typing import Iterator, Tuple
import numpy as np
import struct
from netCDF4 import Dataset

from .base import parse_proj, SENTINEL_THRESHOLD, convert_to_float


class IntermediateProcessor:
    """Processor for WPS-style intermediate binary files.

    Use `iterate_fields(path)` to iterate (arr, header) for each field.
    """

    @staticmethod
    def detect_endian(f) -> str:
        cur = f.tell()
        hdr = f.read(4)
        f.seek(cur)
        if not hdr or len(hdr) < 4:
            return '>'
        try:
            be = struct.unpack('>' + 'i', hdr)[0]
            le = struct.unpack('<' + 'i', hdr)[0]
            if 0 < be <= 100:
                return '>'
            if 0 < le <= 100:
                return '<'
        except Exception:
            pass
        return '>'

    @staticmethod
    def read_record(f, endian: str):
        hdr = f.read(4)
        if not hdr:
            return None
        if len(hdr) < 4:
            raise EOFError('Unexpected EOF reading record length')
        size = struct.unpack(endian + 'I', hdr)[0]
        payload = f.read(size)
        if len(payload) != size:
            raise EOFError('Truncated record payload')
        tail = f.read(4)
        if len(tail) < 4:
            raise EOFError('Truncated record trailing length')
        tail_size = struct.unpack(endian + 'I', tail)[0]
        if tail_size != size:
            raise ValueError('Record length markers do not match')
        return payload

    @staticmethod
    def parse_primary(payload: bytes, endian: str) -> dict:
        if payload is None or len(payload) < 156:
            raise ValueError('Primary header too short')
        hdate = payload[0:24].decode('utf-8', 'replace').rstrip()
        xfcst = struct.unpack(endian + 'f', payload[24:28])[0]
        map_source = payload[28:60].decode('utf-8', 'replace').rstrip()
        field = payload[60:69].decode('utf-8', 'replace').rstrip()
        units = payload[69:94].decode('utf-8', 'replace').rstrip()
        desc = payload[94:140].decode('utf-8', 'replace').rstrip()
        xlvl = struct.unpack(endian + 'f', payload[140:144])[0]
        nx = struct.unpack(endian + 'i', payload[144:148])[0]
        ny = struct.unpack(endian + 'i', payload[148:152])[0]
        iproj = struct.unpack(endian + 'i', payload[152:156])[0]
        return {
            'hdate': hdate,
            'xfcst': xfcst,
            'map_source': map_source,
            'field': field,
            'units': units,
            'desc': desc,
            'xlvl': xlvl,
            'nx': nx,
            'ny': ny,
            'iproj': iproj,
        }

    @staticmethod
    def iterate_fields(path: str, mask_sentinel: bool = True) -> Iterator[Tuple[np.ndarray, dict]]:
        """Yield (arr, header) for each field in the intermediate file.

        This function is defensive: malformed records are skipped and
        sentinel values are converted to NaN when requested.
        """
        with open(path, 'rb') as f:
            endian = IntermediateProcessor.detect_endian(f)

            # consume possible version record
            rec = IntermediateProcessor.read_record(f, endian)
            if rec is None:
                return
            try:
                _ = struct.unpack(endian + 'i', rec)[0]
            except Exception:
                # not a version record, rewind
                f.seek(0)

            while True:
                rec = IntermediateProcessor.read_record(f, endian)
                if rec is None:
                    break

                if len(rec) == 4:
                    try:
                        _ = struct.unpack(endian + 'i', rec)[0]
                        rec = IntermediateProcessor.read_record(f, endian)
                        if rec is None:
                            break
                    except Exception:
                        pass

                try:
                    primary = IntermediateProcessor.parse_primary(rec, endian)
                except Exception:
                    # skip malformed primary header
                    continue

                # projection header
                recp = IntermediateProcessor.read_record(f, endian)
                proj_info = None
                if recp is not None:
                    try:
                        proj_info = parse_proj(recp, primary['iproj'], endian) or {'raw': recp}
                    except Exception:
                        proj_info = {'raw': recp}

                # wind flag
                recw = IntermediateProcessor.read_record(f, endian)
                if recw is None:
                    break

                # slab
                recs = IntermediateProcessor.read_record(f, endian)
                if recs is None:
                    break

                try:
                    arr = np.frombuffer(recs, dtype=np.dtype(endian + 'f4'))
                    arr = arr.reshape((primary['ny'], primary['nx']), order='C')
                    if mask_sentinel and SENTINEL_THRESHOLD is not None:
                        arr = arr.copy()
                        arr[arr > SENTINEL_THRESHOLD] = np.nan
                except Exception:
                    # skip malformed slab
                    continue

                if proj_info and isinstance(proj_info, dict):
                    primary.update(proj_info)

                yield arr, primary

    @staticmethod
    def is_surface(primary: dict) -> bool:
        """Return True if the intermediate primary header represents a surface field."""
        try:
            xl = convert_to_float(primary.get('xlvl'))
        except Exception:
            xl = None
        try:
            if xl is not None and xl >= 200000:
                return True
        except Exception:
            pass
        try:
            xi = int(float(primary.get('xlvl', 0)))
            if xi in (2, 10):
                return True
        except Exception:
            pass
        return False

    @staticmethod
    def is_modlevel(primary: dict) -> bool:
        """Return True if the intermediate primary header represents a model/vertical level."""
        try:
            xl = convert_to_float(primary.get('xlvl'))
        except Exception:
            xl = None
        try:
            if xl is not None and 0 < xl < 200000:
                return True
        except Exception:
            pass
        try:
            xi = int(float(primary.get('xlvl', 0)))
            if xi in (2, 10):
                return True
        except Exception:
            pass
        return False

    @staticmethod
    def load_intermediate_field(int_path: str, target_field: str, target_level=None, prefer_group=None):
        """Convenience loader: find and return (array, primary) for a field.

        Selection logic mirrors the previous script behavior:
        - If `target_level` provided, return exact xlvl match if present.
        - If `prefer_group` is 'surface' or 'modlevel', prefer those groups.
        - Otherwise prefer surface then model-level then first match.
        Returns (None, None) when not found.
        """
        proc = IntermediateProcessor()
        matches = []

        for arr, primary in proc.iterate_fields(int_path, mask_sentinel=True):
            if primary.get('field') != target_field:
                continue
            if target_level is not None:
                try:
                    xl = primary.get('xlvl')
                    if xl is not None and abs(float(xl) - float(target_level)) < 1e-6:
                        return arr, primary
                except Exception:
                    pass
            matches.append((arr, primary))

        if not matches:
            return None, None

        if prefer_group == 'surface':
            for pred in (IntermediateProcessor.is_surface, (lambda p: True)):
                for arr, prim in matches:
                    try:
                        if pred(prim):
                            return arr, prim
                    except Exception:
                        continue
            return matches[0]

        if prefer_group == 'modlevel':
            for pred in (IntermediateProcessor.is_modlevel, (lambda p: True)):
                for arr, prim in matches:
                    try:
                        if pred(prim):
                            return arr, prim
                    except Exception:
                        continue
            return matches[0]

        for pred in (IntermediateProcessor.is_surface, IntermediateProcessor.is_modlevel, (lambda p: True)):
            for arr, prim in matches:
                try:
                    if pred(prim):
                        return arr, prim
                except Exception:
                    continue
        return matches[0]



class NetCDFProcessor:
    """Simple NetCDF processing helper for the visualization module.

    Provides small convenience methods that plotting code can use to
    extract coordinate arrays and read variable slices (time/level).

    Example:
        with NetCDFProcessor(path) as nc:
            coords = nc.extract_coord_vars('sst')
            data, meta = nc.read_variable('sst', time_index=0)
    """

    def __init__(self, path: str):
        self.path = path
        self.ds = Dataset(path)

    def close(self):
        try:
            self.ds.close()
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    @staticmethod
    def _find_variable(ds, candidates):
        for name in candidates:
            if name in ds.variables:
                return name
        return None

    def extract_coord_vars(self, varname: str) -> dict:
        """Return coordinate arrays and variable metadata for `varname`.

        The return value is a dict with keys: `lon`, `lat`, `time`, `level`,
        `varname` and `dimensions`. Missing coords are returned as `None`.
        """
        ds = self.ds
        # common candidate names
        lon_cands = ('lon', 'longitude', 'lons', 'nav_lon')
        lat_cands = ('lat', 'latitude', 'lats', 'nav_lat')
        time_cands = ('time', 'times')
        level_cands = ('level', 'levels', 'lev', 'plev', 'level_height')

        lon_name = self._find_variable(ds, lon_cands)
        lat_name = self._find_variable(ds, lat_cands)
        time_name = self._find_variable(ds, time_cands)
        level_name = self._find_variable(ds, level_cands)

        def read_if(name):
            try:
                return np.array(ds.variables[name][:]) if name else None
            except Exception:
                return None

        lon = read_if(lon_name)
        lat = read_if(lat_name)
        time = read_if(time_name)
        level = read_if(level_name)

        var = ds.variables.get(varname)
        dims = getattr(var, 'dimensions', None)

        return {
            'lon': lon,
            'lat': lat,
            'time': time,
            'level': level,
            'varname': varname,
            'dimensions': dims,
            'lon_name': lon_name,
            'lat_name': lat_name,
            'time_name': time_name,
            'level_name': level_name,
        }

    def read_variable(self, varname: str, time_index=None, level_index=None):
        """Read `varname` from the dataset applying optional time/level indices.

        Returns a tuple `(data_array, meta_dict)` where `meta_dict` contains
        `dimensions`, `shape`, and `dtype`.
        """
        ds = self.ds
        if varname not in ds.variables:
            raise KeyError(f"Variable '{varname}' not found in {self.path}")
        var = ds.variables[varname]
        dims = var.dimensions

        # build slice object for each dimension
        idx = [slice(None)] * len(dims)

        # helper to match dimension name hints
        def find_dim_index(names):
            for i, d in enumerate(dims):
                dn = d.lower()
                for nm in names:
                    if nm in dn:
                        return i
            return None

        if time_index is not None:
            ti = find_dim_index(('time',))
            if ti is not None:
                idx[ti] = time_index

        if level_index is not None:
            li = find_dim_index(('level', 'lev', 'plev', 'height'))
            if li is not None:
                idx[li] = level_index

        data = var[tuple(idx)]
        # coerce to numpy array for downstream code
        try:
            arr = np.array(data)
        except Exception:
            arr = data

        meta = {'dimensions': dims, 'shape': getattr(arr, 'shape', None), 'dtype': getattr(arr, 'dtype', None)}
        return arr, meta


# Backwards-compatible module-level aliases for older imports
load_intermediate_field = IntermediateProcessor.load_intermediate_field
is_surface = IntermediateProcessor.is_surface
is_modlevel = IntermediateProcessor.is_modlevel


