import math
import openmc
import openmc.model

# Point OpenMC to the cross_sections.xml file with all cross section data.
openmc.config["cross_sections"] = (
    "/home/rennoc/nuclear_data/lib80x_hdf5/cross_sections.xml"
)

################################################################################
# Materials
################################################################################

fuel_material = openmc.Material(name="UCO fuel")
fuel_material.add_element("U", 1.0, enrichment=5.0)
fuel_material.add_element("O", 1.5)
fuel_material.add_element("C", 0.5)
fuel_material.set_density("g/cm3", 10.9)

porous_carbon_buffer = openmc.Material(name="porous carbon buffer")
porous_carbon_buffer.add_element("C", 1.0)
porous_carbon_buffer.set_density("g/cm3", 1.0)
porous_carbon_buffer.add_s_alpha_beta("c_Graphite")

inner_pyrolytic_carbon = openmc.Material(name="IPyC")
inner_pyrolytic_carbon.add_element("C", 1.0)
inner_pyrolytic_carbon.set_density("g/cm3", 1.9)
inner_pyrolytic_carbon.add_s_alpha_beta("c_Graphite")

silicon_carbide = openmc.Material(name="SiC")
silicon_carbide.add_element("Si", 1.0)
silicon_carbide.add_element("C", 1.0)
silicon_carbide.set_density("g/cm3", 3.2)

outer_pyrolytic_carbon = openmc.Material(name="OPyC")
outer_pyrolytic_carbon.add_element("C", 1.0)
outer_pyrolytic_carbon.set_density("g/cm3", 1.9)
outer_pyrolytic_carbon.add_s_alpha_beta("c_Graphite")

# Graphite matrix that the TRISO particles are embedded in (the moderator)
graphite = openmc.Material(name="graphite matrix")
graphite.add_element("C", 1.0)
graphite.set_density("g/cm3", 1.7)
graphite.add_s_alpha_beta("c_Graphite")

materials = openmc.Materials(
    [
        fuel_material,
        porous_carbon_buffer,
        inner_pyrolytic_carbon,
        silicon_carbide,
        outer_pyrolytic_carbon,
        graphite,
    ]
)
materials.export_to_xml()

################################################################################
# Single TRISO particle (universe, in its own local coordinates)
################################################################################

um = 1e-4  # cm per micrometer

r0 = 425 / 2 * um  # fuel kernel
r1 = r0 + 100 * um  # buffer
r2 = r1 + 40 * um  # IPyC
r3 = r2 + 35 * um  # SiC
r4 = r3 + 40 * um  # OPyC (outer radius of the particle, 0.04275 cm)

s0, s1, s2, s3 = (openmc.Sphere(r=r) for r in (r0, r1, r2, r3))

triso_cells = [
    openmc.Cell(fill=fuel_material, region=-s0),
    openmc.Cell(fill=porous_carbon_buffer, region=+s0 & -s1),
    openmc.Cell(fill=inner_pyrolytic_carbon, region=+s1 & -s2),
    openmc.Cell(fill=silicon_carbide, region=+s2 & -s3),
    openmc.Cell(fill=outer_pyrolytic_carbon, region=+s3),
]
triso_univ = openmc.Universe(cells=triso_cells)

################################################################################
# Compact (graphite cylinder) holding 18,000 particles
################################################################################

N_PARTICLES = 18_000
compact_radius = 1.5  # cm
target_pf = 0.30  # packing fraction (volume of particles / compact volume)

particle_volume = 4 / 3 * math.pi * r4**3
height = N_PARTICLES * particle_volume / (target_pf * math.pi * compact_radius**2)
print(f"Compact: radius {compact_radius} cm, height {height:.3f} cm")

compact = openmc.model.RightCircularCylinder(
    (0, 0, -height / 2), height, compact_radius, boundary_type="reflective"
)
compact_cell = openmc.Cell(name="compact", region=-compact)

# Randomly pack non-overlapping sphere centers inside the cylinder
print("Packing spheres...")
centers = openmc.model.pack_spheres(
    radius=r4, region=-compact, num_spheres=N_PARTICLES, seed=1
)

trisos = [openmc.model.TRISO(r4, triso_univ, c) for c in centers]

# Put particles into a lattice so OpenMC only checks nearby particles
bb = compact_cell.region.bounding_box
lower_left, upper_right = bb.lower_left, bb.upper_right
target_pitch = 0.15  # cm, gives ~3 particles per lattice element
shape = tuple(
    int(math.ceil((u - l) / target_pitch)) for l, u in zip(lower_left, upper_right)
)
pitch = (upper_right - lower_left) / shape

lattice = openmc.model.create_triso_lattice(trisos, lower_left, pitch, shape, graphite)
compact_cell.fill = lattice

geom = openmc.Geometry([compact_cell])
geom.export_to_xml()

################################################################################
# Settings
################################################################################

settings = openmc.Settings()
settings.run_mode = "eigenvalue"
settings.particles = 10_000
settings.batches = 150
settings.inactive = 50

# Fuel kernels fill only ~3% of the bounding box, which is below the default
# 5% minimum source acceptance, so lower the threshold.
settings.source = openmc.IndependentSource(
    space=openmc.stats.Box(lower_left, upper_right),
    constraints={"fissionable": True},
)
settings.source_rejection_fraction = 0.001

entropy_mesh = openmc.RegularMesh()
entropy_mesh.lower_left = lower_left
entropy_mesh.upper_right = upper_right
entropy_mesh.dimension = (10, 10, 10)
settings.entropy_mesh = entropy_mesh

settings.export_to_xml()

################################################################################
# Plots
################################################################################

width = 2 * compact_radius + 0.2

plot_xy = openmc.SlicePlot()
plot_xy.basis = "xy"
plot_xy.origin = (0, 0, 0)
plot_xy.width = (width, width)
plot_xy.pixels = (800, 800)
plot_xy.color_by = "material"

plot_xz = openmc.SlicePlot()
plot_xz.basis = "xz"
plot_xz.origin = (0, 0, 0)
plot_xz.width = (width, height + 0.2)
plot_xz.pixels = (800, int(800 * (height + 0.2) / width))
plot_xz.color_by = "material"

plots = openmc.Plots([plot_xy, plot_xz])
plots.export_to_xml()
openmc.plot_geometry()

# Run in parallel (6 = one thread per P-core on an i7-12700H)
openmc.run(threads=16)
