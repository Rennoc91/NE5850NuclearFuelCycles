import math

import openmc
import openmc.model
import openmc.stats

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

helium = openmc.Material(name="helium")
helium.add_element("He", 1.0)
helium.set_density("g/cm3", 0.003)

materials = openmc.Materials(
    [
        fuel_material,
        porous_carbon_buffer,
        inner_pyrolytic_carbon,
        silicon_carbide,
        outer_pyrolytic_carbon,
        graphite,
        helium,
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
target_pf = 0.30  # packing fraction (volume of particles / compact volume)

particle_volume = 4 / 3 * math.pi * r4**3
sphere_volume = N_PARTICLES * particle_volume / target_pf
sphere_radius = (3 * sphere_volume / (4 * math.pi)) ** (1 / 3)
print(f"Fuel sphere radius: {sphere_radius:.3f} cm")

fuel_sphere = openmc.Sphere(r=sphere_radius)
sphere_region = -fuel_sphere
sphere_cell = openmc.Cell(name="fuel sphere", region=sphere_region)

# Randomly pack non-overlapping sphere centers inside the sphere
print("Packing spheres...")
centers = openmc.model.pack_spheres(
    radius=r4, region=-fuel_sphere, num_spheres=N_PARTICLES, seed=1
)

trisos = [openmc.model.TRISO(r4, triso_univ, c) for c in centers]

# Put particles into a lattice so OpenMC only checks nearby particles
bb = sphere_region.bounding_box
lower_left, upper_right = bb.lower_left, bb.upper_right
target_pitch = 0.15  # cm, gives ~3 particles per lattice element
shape = tuple(
    math.ceil((u - l) / target_pitch) for l, u in zip(lower_left, upper_right)
)
pitch = (upper_right - lower_left) / shape

triso_lattice = openmc.model.create_triso_lattice(
    trisos, lower_left, pitch, shape, graphite
)
sphere_cell.fill = triso_lattice

matrix_cell = openmc.Cell(name="helium gap", fill=helium, region=+fuel_sphere)
unit_univ = openmc.Universe(cells=[sphere_cell, matrix_cell])

gap = 0.4  # cm
sphere_pitch = 2 * sphere_radius + gap

grid = openmc.RectLattice(name="3x3 sphere grid")
grid.lower_left = (-1.5 * sphere_pitch, 1.5 * sphere_pitch)
grid.pitch = (sphere_pitch, sphere_pitch)
grid.universes = [[unit_univ] * 3 for _ in range(3)]

half = 1.5 * sphere_pitch
outer_box = openmc.model.RectangularParallelepiped(
    -half,
    half,
    -half,
    half,
    -sphere_pitch / 2,
    sphere_pitch / 2,
    boundary_type="vacuum",
)
outer_region = -outer_box
outer_cell = openmc.Cell(name="grid", fill=grid, region=outer_region)

geom = openmc.Geometry([outer_cell])
geom.export_to_xml()

################################################################################
# Settings
################################################################################
box_bb = outer_region.bounding_box

settings = openmc.Settings()
settings.run_mode = "eigenvalue"
settings.particles = 10000
settings.batches = 150
settings.inactive = 50

settings.source = openmc.IndependentSource(
    space=openmc.stats.Box(box_bb.lower_left, box_bb.upper_right),
    constraints={"fissionable": True},
)
settings.source_rejection_fraction = 0.001

entropy_mesh = openmc.RegularMesh()
entropy_mesh.lower_left = box_bb.lower_left
entropy_mesh.upper_right = box_bb.upper_right
entropy_mesh.dimension = (9, 9, 3)
settings.entropy_mesh = entropy_mesh

settings.export_to_xml()

################################################################################
# Plots
################################################################################

width = 3 * sphere_pitch + 0.2
depth = sphere_pitch + 0.2

plot_xy = openmc.SlicePlot()
plot_xy.basis = "xy"
plot_xy.origin = (0, 0, 0)
plot_xy.width = (width, width)
plot_xy.pixels = (1000, 1000)
plot_xy.color_by = "material"

plot_xz = openmc.SlicePlot()
plot_xz.basis = "xz"
plot_xz.origin = (0, 0, 0)
plot_xz.width = (width, depth)
plot_xz.pixels = (1000, int(1000 * depth / width))
plot_xz.color_by = "material"

plots = openmc.Plots([plot_xy, plot_xz])
plots.export_to_xml()
openmc.plot_geometry()

openmc.run()
