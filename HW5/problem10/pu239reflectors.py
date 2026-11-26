import matplotlib.pyplot as plt
import numpy as np
import openmc
import openmc.stats
import pandas as pd
from matplotlib.patches import Patch

core_rho = 19.82  # g/cm^3
thick = 10.0  # cm of reflector

## Materials
core = openmc.Material(name="Plutonium-239")
core.add_nuclide("Pu239", 1, "wo")
core.set_density("g/cm3", core_rho)

water = openmc.Material(name="Water")
water.add_element("H", 2.0)
water.add_element("O", 1.0)
water.set_density("g/cm3", 1.0)
water.add_s_alpha_beta("c_H_in_H2O")

lead = openmc.Material(name="Lead")
lead.add_element("Pb", 1.0)
lead.set_density("g/cm3", 11.35)

graphite = openmc.Material(name="Graphite")
graphite.add_element("C", 1.0)
graphite.set_density("g/cm3", 1.70)
graphite.add_s_alpha_beta("c_Graphite")

mgo = openmc.Material(name="Magnesium Oxide")
mgo.add_element("Mg", 1.0)
mgo.add_element("O", 1.0)
mgo.set_density("g/cm3", 3.58)

du = openmc.Material(name="Depleted Uranium")
du.add_nuclide("U238", 0.988, "wo")
du.add_nuclide("U235", 0.002, "wo")
du.set_density("g/cm3", 18.9)

reflectors = [water, lead, graphite, mgo, du]


def build_model(R, reflect, t, particles=20000, batches=150, inactive=50):
    s1 = openmc.Sphere(r=R)
    s2 = openmc.Sphere(r=R + t, boundary_type="vacuum")
    cells = [
        openmc.Cell(fill=core, region=-s1),
        openmc.Cell(fill=reflect, region=+s1 & -s2),
    ]
    materials = [core, reflect]

    settings = openmc.Settings()
    settings.batches = batches
    settings.inactive = inactive
    settings.particles = particles
    settings.source = openmc.IndependentSource(space=openmc.stats.Point((0, 0, 0)))

    mesh = openmc.RegularMesh()
    mesh.lower_left = (-R, -R, -R)
    mesh.upper_right = (R, R, R)
    mesh.dimension = (8, 8, 8)
    settings.entropy_mesh = mesh

    return openmc.Model(openmc.Geometry(cells), openmc.Materials(materials), settings)


rows = []

for refl in reflectors:
    tag = refl.name.replace(" ", "_")
    print(f"==={refl.name}===")
    R_crit, guesses, keffs = openmc.search_for_keff(
        build_model,
        bracket=[2.0, 5.0],
        model_args={"reflect": refl, "t": thick},
        tol=1e-3,
        print_iterations=True,
        run_args={"output": False, "cwd": f"runs/{tag}"},
    )
    V = 4 / 3 * np.pi * R_crit**3
    print(f"R = {R_crit:.3f} cm, mass = {core_rho * V / 1000:.2f} kg")

    model = build_model(R_crit, refl, thick)
    R_out = R_crit + thick
    L = 2.4 * R_out

    # confirmation run at R_crit with more histories
    model.settings.particles = 100_000
    model.settings.batches = 250
    model.settings.inactive = 50
    sp_path = model.run(cwd=f"runs/{tag}/final", output=False)

    with openmc.StatePoint(sp_path) as sp:
        k = sp.keff  # ufloat: .nominal_value, .std_dev
        gt = sp.global_tallies
        names = [n.decode() if isinstance(n, bytes) else n for n in gt["name"]]
        i = names.index("leakage")
        leak = gt["mean"][i]
        leak_sd = gt["std_dev"][i]
        entropy = np.array(sp.entropy)

    # doubled-thickness test: does more reflector return more neutrons?
    model2 = build_model(R_crit, refl, 1.5 * thick)
    model2.settings.particles = 100_000
    model2.settings.batches = 250
    model2.settings.inactive = 50
    sp2_path = model2.run(cwd=f"runs/{tag}/double", output=False)

    with openmc.StatePoint(sp2_path) as sp2:
        k2 = sp2.keff
        assert k2 is not None
        gt2 = sp2.global_tallies
        names2 = [n.decode() if isinstance(n, bytes) else n for n in gt2["name"]]
        leak2 = gt2["mean"][names2.index("leakage")]

    dk = k2.nominal_value - k.nominal_value
    dk_sigma = (k2.std_dev**2 + k.std_dev**2) ** 0.5

    rows.append(
        {
            "reflector": refl.name,
            "R_crit_cm": R_crit,
            "mass_kg": core_rho * V / 1000,
            "k": k.nominal_value,
            "sigma": k.std_dev,
            "CI95_low": k.nominal_value - 1.96 * k.std_dev,
            "CI95_high": k.nominal_value + 1.96 * k.std_dev,
            "leakage": leak,
            "leakage_sigma": leak_sd,
            "k_double": k2.nominal_value,
            "dk_double": dk,
            "dk_sigma": dk_sigma,
            "dk_in_sigma": dk / dk_sigma,
            "leakage_double": leak2,
        }
    )

    fig, ax = plt.subplots(figsize=(7, 7))
    model.geometry.root_universe.plot(
        basis="xz",
        origin=(0, 0, 0),
        width=(L, L),
        pixels=(800, 800),
        color_by="material",
        colors={core: "firebrick", refl: "steelblue"},
        legend=False,  # material names in a legend
        axes=ax,
    )
    handles = [
        Patch(facecolor="firebrick", label="Pu-239 core"),
        Patch(facecolor="steelblue", label=refl.name),
    ]
    # axis labels in cm
    ax.set_xlabel("x (cm)")
    ax.set_ylabel("z (cm)")
    ax.legend(handles=handles, loc="upper right", frameon=False, fontsize=9)
    fig.savefig(f"runs/{tag}/{tag}_geometry.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    fig2, ax2 = plt.subplots(figsize=(6, 4))
    ax2.plot(range(1, len(entropy) + 1), entropy)
    ax2.axvline(
        model.settings.inactive, ls="--", c="k", label="end of inactive batches"
    )
    ax2.set_xlabel("batch")
    ax2.set_ylabel("Shannon entropy")
    ax2.set_title(f"Source convergence: {refl.name}")
    ax2.legend(frameon=False)
    fig2.savefig(f"runs/{tag}/{tag}_entropy.png", dpi=200, bbox_inches="tight")
    plt.close(fig2)

df = pd.DataFrame(rows)
print(df.to_string(index=False, float_format=lambda x: f"{x:.5f}"))
df.to_csv("results.csv", index=False)
