import openmc
import openmc.data

# Point OpenMC at your cross section library (edit this path)
openmc.config['cross_sections'] = '/home/rennoc/nuclear_data/lib80x_hdf5/cross_sections.xml'

TEMP = "294K"  # falls back to the first available temperature if missing

# Reaction names -> ENDF MT numbers
MT = {
    "total": 1,
    "elastic": 2,
    "inelastic": 4,
    "fission": 18,
    "gamma": 102,      # radiative capture (n,gamma)
    "capture": 102,
    "alpha": 107,      # (n,alpha)
    "proton": 103,     # (n,p)
    "n2n": 16,         # (n,2n)
}

_library = openmc.data.DataLibrary.from_xml()
_cache = {}


def _load(nuclide):
    if nuclide not in _cache:
        path = _library.get_by_material(nuclide)["path"]
        _cache[nuclide] = openmc.data.IncidentNeutron.from_hdf5(path)
    return _cache[nuclide]


def _sigma_mt(data, mt, E):
    if mt not in data.reactions:
        return 0.0
    temps = data.temperatures
    t = TEMP if TEMP in temps else temps[0]
    return float(data[mt].xs[t](E))


def _nu(data, E):
    """Total neutrons per fission (prompt + delayed)."""
    if 18 not in data.reactions:
        return 0.0
    return sum(float(p.yield_(E)) for p in data[18].products if p.particle == "neutron")


# MTs that are sums of other reactions, so they would double count
_SUMMED = {1, 3, 4, 27, 101, 19, 20, 21, 38}

def _total(data, E):
    if 1 in data.reactions:
        return _sigma_mt(data, 1, E)
    return sum(_sigma_mt(data, mt, E)
               for mt in data.reactions.keys()
               if 1 < mt < 200 and mt not in _SUMMED)


def get_xs(nuclide, reaction, energy_eV):
    """
    Return a pointwise value from the nuclear data library.

    nuclide    : e.g. "U235", "Pu239"
    reaction   : "total", "elastic", "inelastic", "fission", "gamma"/"capture",
                 "alpha", "proton", "n2n", "absorption" (= fission + gamma),
                 "nu" (total neutrons per fission), or an integer MT number
    energy_eV  : neutron energy in eV (thermal = 0.0253, 2 MeV = 2e6)

    Returns barns for cross sections, or neutrons/fission for "nu".
    """
    data = _load(nuclide)
    if isinstance(reaction, int):
        return _sigma_mt(data, reaction, energy_eV)
    r = reaction.lower()
    if r == "nu":
        return _nu(data, energy_eV)
    if r == "absorption":
        return _sigma_mt(data, 18, energy_eV) + _sigma_mt(data, 102, energy_eV)
    if r == "total":
        return _total(data, energy_eV)
    if r == "scattering":
        inel = _sigma_mt(data, 4, energy_eV)
        if inel == 0.0:
            # MT 4 may not be stored, so sum the discrete levels (51-90) and continuum (91)
            inel = sum(_sigma_mt(data, mt, energy_eV) for mt in range(51, 92))
        return _sigma_mt(data, 2, energy_eV) + inel
    return _sigma_mt(data, MT[r], energy_eV)
