from .wyckoff_position import WyckoffPosition, WyckoffPositionNumeric, get_shifts
from .unique_list import UniqueListMod1
from ..symmetry.orbitals import num_orbitals, orbitals_sets_dic, OrbitalsInfo
from ..cached_einsum import cached_einsum
import copy
from functools import cached_property
import itertools
import numpy as np
import logging
from ..symmetry.orbitals import Bessel_j_radial_int, Projector

logger = logging.getLogger(__name__)


try:
    from jax import config
    config.update("jax_enable_x64", True)
    from jax import numpy as jnp
    from jax.scipy.optimize import minimize as jminimize
    from jax import jit as jjit
except ImportError:
    # logger.warning("jax not found, will use numpy insrtead")
    import numpy as jnp
    from scipy.optimize import minimize as jminimize
    from functools import partial as jjit



class Projection:
    """	
    A class to store initial projection. One object correspondsto a set of projections related by symmetry.
    If it is on a wyckoff position with multiplicity >1, all the points in the orbit should be included, 
    (or by spacegroup, they will be added automatically).

    Parameters
    ----------
    position_num : np.array(shape=(n,3,), dtype=float) or str
        The position of the projection if fractional coordinates.
        provided less positions than in the orbit, then the rest will be generated 
        by spacegroup symmetries. If provided more - only the provided ones will be used, but the spacegroup symmetries will not be applied to them. 
    position_str : str
        comma-separated positions with x,y,z being the free variables, 
        e.g.  "x,y,z", "x,x-y,1/2", etc.
        in fractional coordinates. If provided, the position_num is ignored
    orbital : str
        The orbital of the projection.  e.g. "s", "p", "sp3 etc. or several separated by a semicolon (e.g. "s;p")	
    spacegroup : irrep.spacegroup.SpaceGroup
        The spacegroup of the structure. All points equivalent to the given ones are also added 
        (not needed if wyckoff_position is provided)
    radial_nodes : int
        number of nodes in the radial function (e.g. 0 is equivalent to r=1 in wannier90 projections)
    spread_factor : float
        multiplier for the spread of the radial function (in Bohr). The radial function is proportional exp(-r/((nodes+1)*spread_factor))
        equivalent to zona=1/spread_factor in wannier90 projections
    void : bool
        if true, create an empty object, to be filled later
    wyckoff_position : WyckoffPosition or WyckoffPositionNumeric
        The wyckoff position of the projection. If provided, the position_num and position_str nd spacegroup are ignored
    free_var_values : np.array(shape=(n,), dtype=float)
        The values of the free variables in the position_str
    spinor : bool
        If True, the projection is a spinor (overrides the spacegroup.spinor)
    rotate_basis : bool
        If True, the basis for the projection is rotated for each site according to the spacegroup (experimental)
        If False, the basis is the same for all sites (old behaviour)
    zaxis : np.array(shape=(3,), dtype=float)
        The z-axis of the basis, if rotate_basis is True
    xaxis : np.array(shape=(3,), dtype=float)
        The x-axis of the basis, if rotate_basis is True

    Notes
    -----
    * if both xaxis and zaxis are provided, they should be orthogonal
    * if only one of xaxis and zaxis is provided, the other is calculated as the perpendicular vector, coplanar with the provided one and the default one
    * if neither xaxis nor zaxis are provided, the default basis is used
    * the yaxis is calculated as the cross product of zaxis and xaxis
    * the spinor basis is NOT rotated, i.e. all wannier functions are in the sigma-z basis

    Attributes
    ----------
    orbitals : list(str)
        The orbitals of the projection
    wyckoff_position : WyckoffPosition or WyckoffPositionNumeric
        The wyckoff position of the projection
    spinor : bool
        If True, the projection is a spinor
    basis_list : list(np.array(shape=(3,3), dtype=float))
        The basis for each site (row-vectors)
    """

    def __init__(self,
                 position_sym=None,
                 position_num=None,
                 spacegroup=None,
                 wyckoff_position=None,
                 orbital='s',
                 void=False,
                 free_var_values=None,
                 spinor=None,
                 rotate_basis=True,
                 basis_list=None,
                 radial_nodes=0,
                 spread_factor=1.0,
                 zaxis=None,
                 xaxis=None,
                 do_not_split_projections=False,
                 atom_name=None):
        if void:
            return
        if do_not_split_projections:
            self.orbitals = [orbital]
        else:
            self.orbitals = orbital.split(";")
        self.radial_nodes = radial_nodes
        self.spread_factor = spread_factor

        # if none - generate a random 5-letter name for the atom,
        if atom_name is None:
            atom_name = ''.join([np.random.choice(list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")) for _ in range(5)])
        self.atom_name = atom_name

        if wyckoff_position is not None:
            self.wyckoff_position = wyckoff_position
        else:
            assert spacegroup is not None, "either wyckoff_position or spacegroup should be provided"
            if position_num is None:
                assert position_sym is not None, "either position_num or position_str should be provided"
                self.wyckoff_position = WyckoffPosition(position_str=position_sym,
                                                    spacegroup=spacegroup,
                                                    free_var_values=free_var_values)
            else:
                assert position_sym is None, "position_num and position_str should NOT be provided together"
                position_num = np.array(position_num, dtype=float)
                if position_num.ndim == 1:
                    position_num = position_num[None, :]
                self.wyckoff_position = WyckoffPositionNumeric(positions=position_num,
                                                    spacegroup=spacegroup)
        if spinor is None:
            if spacegroup is not None:
                spinor = spacegroup.spinor
            elif wyckoff_position is not None:
                spinor = wyckoff_position.spacegroup.spinor
            else:
                spinor = False
        self.spinor = spinor

        if basis_list is not None:
            if rotate_basis:
                logger.warning("basis list is provided, rotate_basis is ignored")
            for i, b in enumerate(basis_list):
                b = np.array(b, dtype=float)
                assert b.shape == (3, 3), f"basis_list[{i}] should be a 3x3 matrix, not {b.shape}"
                assert np.allclose(b @ b.T, np.eye(3), atol=1e-8), f"basis_list[{i}] should be an orthogonal matrix, not {b}"
            self.basis_list = np.array(basis_list)
        else:
            basis0 = read_xzaxis(xaxis, zaxis)
            if rotate_basis:
                self.basis_list = [basis0 @ rot.T for rot in self.wyckoff_position.rotations_cart]
            else:
                self.basis_list = [basis0] * self.num_points

    @cached_property
    def real_lattice(self):
        return self.wyckoff_position.spacegroup.lattice

    @cached_property
    def unit_cell_volume(self):
        return np.abs(np.linalg.det(self.real_lattice))

    @cached_property
    def reciprocal_lattice(self):
        return self.wyckoff_position.spacegroup.recip_lattice

    @property
    def wannier_centers_red(self):
        """Wannier centers in reduced coordinates. Shape (num_wann, 3)"""
        return np.array([pos for pos in self.wyckoff_position.positions for _ in range(self.num_wann_per_site)], dtype=float)

    @property
    def atom_centers_red(self):
        """Wannier centers in reduced coordinates. Shape (num_wann, 3)"""
        return self.wyckoff_position.positions.copy()

    @property
    def wannier_to_atom_map(self):
        """Map from wannier functions to atoms. Shape (num_wann,)"""
        return np.array([i for i in range(self.num_points) for _ in range(self.num_wann_per_site)], dtype=int)

    @property
    def wannier_centers_cart(self):
        return self.wannier_centers_red @ self.wyckoff_position.spacegroup.lattice


    @property
    def spacegroup(self):
        return self.wyckoff_position.spacegroup

    @property
    def positions(self):
        """Positions of the projections in fractional coordinates. Shape (n_points, 3)"""
        return self.wyckoff_position.positions

    @property
    def num_wann_per_site_scalar(self):
        """number of wannier functions per site (without spin)"""
        from .orbitals import num_orbitals
        return sum(num_orbitals(o) for o in self.orbitals)

    @property
    def num_wann_per_site(self):
        """number of wannier functions per site (with spin)"""
        return self.num_wann_per_site_scalar * self.nspinor

    @property
    def num_points(self):
        """number of points in the projection (i.e. number of sites in the orbit)"""
        return self.wyckoff_position.num_points

    @property
    def num_wann_scalar(self):
        """total number of wannier functions in the projection (number of sites in the orbit multiplied by number of wannier functions per site)
        with spin NOT TAKEN into account"""
        return self.num_points * self.num_wann_per_site_scalar


    @property
    def nspinor(self):
        return 2 if self.spinor else 1


    @property
    def num_wann(self):
        """total number of wannier functions in the projection (number of sites in the orbit multiplied by number of wannier functions per site)
        with spin TAKEN into account"""
        return self.num_points * self.num_wann_per_site

    @property
    def orbitals_str(self):
        return ";".join(self.orbitals)

    def split(self):
        """
        assuming that Projections may contain several orbitals, this function splits them into separate projections
        if there is only one - a list with one element is returned
        """
        return [Projection(wyckoff_position=self.wyckoff_position, orbital=o) for o in self.orbitals]

    def copy(self):
        new = Projection(void=True)
        new.orbitals = self.orbitals
        new.spinor = self.spinor
        new.wyckoff_position = self.wyckoff_position
        new.basis_list = self.basis_list
        new.radial_nodes = 0
        new.spread_factor = 1.0
        return new

    def __add__(self, other):
        new = self.copy()
        if other is not None:
            assert self.wyckoff_position == other.wyckoff_position, f"Cannot add projections from different wyckoff positions {self.wyckoff_position} and {other.wyckoff_position}"
            assert np.allclose(self.basis_list, other.basis_list), f"Cannot add projections with different basis_list {self.basis_list} and {other.basis_list}"
            new.orbitals += other.orbitals
        return new

    def __radd__(self, other):
        return self.__add__(other)

    def __str__(self):
        return (f"Projection {self.wyckoff_position.string}:{self.orbitals} with {self.num_wann} Wannier functions ({self.num_wann_scalar} per spin x{self.nspinor} spins) \n" +
                f" on {self.num_points} points ({self.num_wann_per_site} per site)"
               # + self.wyckoff_position.__str__()
        )

    def write_wannier90(self, mod1=False):
        string = ""
        for o in self.orbitals:
            for i, pos in enumerate(self.wyckoff_position.positions):
                if mod1:
                    pos = pos % 1
                s1 = f"f={pos[0]:.12f}, {pos[1]:.12f}, {pos[2]:.12f}: {o}"
                basis_loc = self.basis_list[i]
                if not np.allclose(basis_loc, np.eye(3)):
                    zaxis = basis_loc[2, :]
                    xaxis = basis_loc[0, :]
                    s1 += f":z={zaxis[0]:.12f},{zaxis[1]:.12f},{zaxis[2]:.12f}"
                    s1 += f":x={xaxis[0]:.12f},{xaxis[1]:.12f},{xaxis[2]:.12f}"
                if self.radial_nodes > 0:
                    s1 += f":r={self.radial_nodes + 1}"
                if abs(self.spread_factor - 1.0) > 1e-6:
                    s1 += f":zona={1. / self.spread_factor:.6f}"
                string += f"{s1}\n"
        return string

    @cached_property
    def str_short(self):
        return f"{self.wyckoff_position.string}:{self.orbitals}"

    def get_positions_and_orbitals(self):
        """
        Returns
        -------
        list(np.ndarray(shape=(3,), dtype=float))
            The positions of the projections
        list(str)
            The orbitals of the projections (each orbital , e.g. pz, sp3-2, dx2-y2, etc.)
        """
        from .orbitals import orbitals_sets_dic
        orbitals = []
        positions = []
        for pos in self.positions:
            for orb in self.orbitals:
                for o in orbitals_sets_dic[orb]:
                    orbitals.append(o)
                    positions.append(pos)
        return positions, orbitals

    def get_orbitals_info(self):
        pos_list, orb_list = self.get_positions_and_orbitals()
        return OrbitalsInfo(positions=pos_list, orbitals=orb_list,
                            radial_nodes=[self.radial_nodes] * self.num_wann_scalar,
                            spread_factors=[self.spread_factor] * self.num_wann_scalar,
                            basises=[bas  for bas in self.basis_list for _ in range(self.num_wann_per_site_scalar)],
                            spinor=self.spinor)
    def get_wannier_names(self):
        """
        Returns
        -------
        list(str)
            The names of the wannier functions (each orbital , e.g. pz, sp3-2, dx2-y2, etc.)
        """
        from .orbitals import orbitals_sets_dic
        lst = [f"{self.atom_name}-{i}-{o}" for i in range(len(self.positions)) for orb in self.orbitals for o in orbitals_sets_dic[orb]]
        if self.spinor:
            lst = [f"{s}-{spin}" for s in lst for spin in ["up", "down"]]
        return lst

    @property
    def num_free_vars(self):
        return self.wyckoff_position.num_free_vars


class ProjectionsSet:

    """
    class to store the set of projections. Unifies several object of the :class:`Projection` class.

    Parameters
    ------------
    projections : list(Projection) or Projection or ProjectionsSet
        The projections to be included in the set. 
    """

    def __init__(self,
                 projections=[]):
        if isinstance(projections, ProjectionsSet):
            self.__dict__.update(projections.__dict__)
            return
        elif isinstance(projections, Projection):
            projections = [projections]
        self.spinor = None
        for i, p in enumerate(projections):
            assert isinstance(p, Projection), f"element {i} of list 'projections' should be a Projection, not {p}"
            self.set_spinor(p.spinor)
        self.projections = copy.copy(projections)

    def copy(self):
        return ProjectionsSet(projections=[p.copy() for p in self.projections])

    def set_spinor(self, spinor: bool):
        """Set if the projection is a spinor or not. 
        If it is already set, the new value should be the same as the old one, otherwise an error is raised.

        Parameters
        ----------
        spinor : bool
            If True, the projection is a spinor
        """
        if self.spinor is None:
            self.spinor = spinor
        else:
            assert self.spinor == spinor, f"spinor should be the same for all projections. Previously set to {self.spinor}, now trying to set to {spinor}"

    @property
    def num_proj(self):
        """number of :class:`Projection` objects in the set"""
        return len(self.projections)

    def __len__(self):
        """same as num_proj, to make it possible to use len() function on ProjectionsSet"""
        return self.num_proj

    @property
    def num_points(self):
        """number of points in all projections in the set (i.e. number of sites in all orbits)"""
        logger.info(f"finding num points from {self.num_proj} projections")
        return sum([p.wyckoff_position.num_points for p in self.projections])

    @property
    def num_wann(self):
        """total number of wannier functions in all projections in the set (number of sites in all orbits multiplied by number of wannier functions per site)
        with spin TAKEN into account (i.e. multiplied by 2 if spinor)"""
        return sum([p.num_wann for p in self.projections])

    def get_wannier_names(self):
        return sum((p.get_wannier_names() for p in self.projections), [])

    @property
    def num_wann_scalar(self):
        """total number of wannier functions in all projections in the set (number of sites in all orbits multiplied by number of wannier functions per site)
        with spin NOT TAKEN into account"""
        return sum([p.num_wann_scalar for p in self.projections])

    def add(self, projection):
        self.projections.append(projection)
        self.set_spinor(projection.spinor)

    def __add__(self, other):
        new = ProjectionsSet(projections=self.projections + other.projections)
        new.clear_cached_properties()
        return new

    def __str__(self):
        return (f"ProjectionsSet with {self.num_wann} Wannier functions and {self.num_free_vars} free variables\n" +
                "\n".join([str(p) for p in self.projections])
                )

    @property
    def wannier_centers_red(self):
        """Initial Wannier centers in reduced coordinates (corresponding to the sites of the projections). Shape (num_wann, 3) The final Wannier centers after wannierisation may be different"""
        return np.concatenate([p.wannier_centers_red for p in self.projections], axis=0)

    @property
    def real_lattice(self):
        if len(self.projections) == 0:
            return np.eye(3)
        return self.projections[0].wyckoff_position.spacegroup.lattice

    @property
    def reciprocal_lattice(self):
        if len(self.projections) == 0:
            return np.eye(3)
        return self.projections[0].wyckoff_position.spacegroup.reciprocal_lattice

    @property
    def unit_cell_volume(self):
        if len(self.projections) == 0:
            raise ValueError("ProjectionsSet is empty, cannot get unit cell volume")
        return self.projections[0].unit_cell_volume

    @property
    def wannier_centers_cart(self):
        """Initial Wannier centers in cartesian coordinates (corresponding to the sites of the projections). Shape (num_wann, 3) The final Wannier centers after wannierisation may be different"""
        return self.wannier_centers_red @ self.real_lattice

    @cached_property
    def num_free_vars_wyckoff(self):
        return sum([p.wyckoff_position.num_free_vars for p in self.projections])

    def as_numeric(self):
        new = self.copy()
        for p in new.projections:
            p.wyckoff_position = p.wyckoff_position.as_numeric()
        return new

    def split_orbitals(self):
        return ProjectionsSet(sum((p.split() for p in self.projections), []))

    @property
    def map_free_vars(self):
        """
        get the mapping from free variables to positions of the points

        Returns
        -------
        np.ndarray(shape=(n_points, 3, num_free_vars_wyckoff), dtype=float)
            The rotation matrices of the symmetry operations
        np.ndarray(shape=(n_points, 3), dtype=float)
            The translation vectors of the symmetry operations
        """

        if not hasattr(self, "map_free_vars_cached"):
            # print ("mapping free vars"	)
            maps = [p.wyckoff_position.map_orbit_on_free_vars for p in self.projections]
            rotations = np.zeros((self.num_points, 3, self.num_free_vars_wyckoff), dtype=float)
            translations = np.zeros((self.num_points, 3), dtype=float)
            rot = [m[0] for m in maps]
            trans = [m[1] for m in maps]
            self._vars_end = np.cumsum([m[0].shape[-1] for m in maps])
            self._vars_start = np.concatenate(([0], self._vars_end[:-1]))
            self._pos_end = np.cumsum([m[0].shape[0] for m in maps])
            self._pos_start = np.concatenate(([0], self._pos_end[:-1]))
            for r, t, vs, ve, ps, pe in zip(rot, trans, self._vars_start, self._vars_end, self._pos_start, self._pos_end):
                rotations[ps:pe, :, vs:ve] = r
                translations[ps:pe] = t
            self.map_free_vars_cached = rotations, translations
        return self.map_free_vars_cached

    @property
    def num_free_vars(self):
        return self.map_free_vars[0].shape[2]

    @property
    def spacegroup(self):
        if len(self.projections) == 0:
            return None
        return self.projections[0].spacegroup

    @property
    def num_wann_per_site_list(self):
        """
        Returns:
        --------
        np.array(int, shape=(n_points,))
            for each point - a value od how many wannier functioons there are on this point
        """
        return np.array(sum(([p.num_wann_per_site] * p.num_points for p in self.projections), []))

    @property
    def num_wann_per_site_scalar_list(self):
        """
        Returns:
        --------
        np.array(int, shape=(n_points,))
            for each point - a value od how many wannier functioons there are on this point, with spin NOT TAKEN into account
        """
        return np.array(sum(([p.num_wann_per_site_scalar] * p.num_points for p in self.projections), []))


    @property
    def vars_end(self):
        self.map_free_vars
        return self._vars_end

    @property
    def vars_start(self):
        self.map_free_vars
        return self._vars_start

    @property
    def pos_end(self):
        self.map_free_vars
        return self._pos_end

    @property
    def pos_start(self):
        self.map_free_vars
        return self._pos_start

    def get_positions_from_free_vars(self, free_vars):
        rotations, translations = self.map_free_vars
        return rotations @ free_vars + translations

    def get_positions(self):
        return self.get_positions_from_free_vars(self.free_var_values)

    def get_distances(self):
        pos = self.get_positions()
        return find_distance_periodic(pos, self.projections[0].wyckoff_position.spacegroup.Lattice, max_shift=2)

    def get_min_distance(self):
        return np.min([l[i:].min() for i, l in enumerate(self.get_distances())])


    def join_same_wyckoff(self, unmergable=[], use_unmergable_defaults=True):
        """
        merge different projections on the same wyckoff positions 
        """
        if use_unmergable_defaults:
            unmergable_loc = [('s', 'sp3'), ('p', 'sp3')]  # TODO : add more
        else:
            unmergable_loc = []
        unmergable_loc += unmergable

        stick = []
        istick = []
        for i, p in enumerate(self.projections):
            found = False
            for st, ist in zip(stick, istick):
                if st[0].wyckoff_position == p.wyckoff_position:
                    for p2 in st:
                        proj1 = set(p.orbitals)
                        proj2 = set(p2.orbitals)
                        # check if they may be merged
                        logger.info(f"checking if they may be merged {proj1} and {proj2}")
                        merge = True
                        for p1, p2 in itertools.product(proj1, proj2):
                            logger.info(p1, p2)
                            if (p1 == p2 or
                                    (p1, p2) in unmergable_loc or
                                    (p2, p1) in unmergable_loc
                                    ):
                                logger.info("not merging")
                                merge = False
                                break
                        else:
                            logger.info("merging")
                        if not merge:
                            break
                    else:
                        st.append(p)
                        ist.append(i)
                        found = True
                    break
            if not found:
                stick.append([p])
                istick.append([i])
        num_free_vars_new_per_group = [self.vars_end[ist[0]] - self.vars_start[ist[0]] for ist in istick]
        srt = np.argsort(num_free_vars_new_per_group)
        stick = [stick[i] for i in srt]
        istick = [istick[i] for i in srt]
        new_projections = []
        for st in stick:
            projection = sum(st, None)
            new_projections.append(projection)
        self.projections = new_projections
        self.clear_cached_properties()

    @property
    def atom_centers_red(self):
        return np.concatenate([p.atom_centers_red for p in self.projections], axis=0)

    @property
    def wannier_to_atom_map(self):
        return np.concatenate([p.wannier_to_atom_map + start for p, start in zip(self.projections, np.cumsum([0] + [p.num_points for p in self.projections]))], axis=0)


    def clear_cached_properties(self, attributes=None):
        """
        Clear the cached properties

        Parameters:
        -----------
        attributes: list(str)
            The list of attributes to clear. If None, all cached properties are cleared
        """
        if attributes is None:
            attributes = ["map_free_vars_cached", "_free_vars", "num_wann_per_site",
                # "num_points", "num_wann",
                "num_free_vars_wyckoff",]
        for attr in attributes:
            if hasattr(self, attr):
                delattr(self, attr)

    def stick_to_atoms(self, atoms=[]):
        """
        NOT SURE IF THIS IS NEEDED NEITHER IF IT WORKS PROPERLY

        Reduces the number of free variables by sticking together the ones that correspond to the same wyckoff position but different projections

        resets the free_vars and clears the cached properties
        and sets map_free_vars to the new map

        Parameters
        ----------
        atoms : np.ndarray(shape=(num_atoms,3), dtype=float)
            List of atomic positions
        """

        fixed = []
        atoms_filled = np.zeros(len(atoms), dtype=bool)
        num_free_vars_new = 0
        for p in self.projections:
            fixed.append(p.wyckoff_position.stick_to_atoms(atoms=atoms, atoms_filled=atoms_filled))
            if fixed[-1] is None:
                num_free_vars_new += p.wyckoff_position.num_free_vars
        new_map = np.zeros((self.num_free_vars, num_free_vars_new), dtype=int)
        new_map_fix = np.zeros(self.num_free_vars, dtype=float)
        start = 0
        for i, p in enumerate(self.projections):
            if fixed[i] is None:
                nvar_loc = self.vars_end[i] - self.vars_start[i]
                end = start + nvar_loc
                new_map[self.vars_start[i]:self.vars_end[i], start:end] = np.eye(nvar_loc, dtype=int)
                start = end
            else:
                new_map_fix[self.vars_start[i]:self.vars_end[i]] = fixed[i]
        rot, trans = self.map_free_vars
        self.clear_cached_properties(["_free_vars"])
        self.map_free_vars_cached = rot @ new_map, rot @ new_map_fix + trans
        # logger.info(f"updated rot,trans  {self.map_free_vars[0].shape}, {self.map_free_vars[1].shape}")
        # logger.info(f"updated rot,trans  {self.map_free_vars_cached[0].shape}, {self.map_free_vars_cached[1].shape}")


    def write_wannier90(self, mod1=False, beginend=True, numwann=True):
        """
        return a string of wannier90 input file
        for projections

        Parameters
        ----------
        mod1 : bool
            If True, the positions are printed modulo 1
        beginend : bool
            If True, the begin projections and end projections lines are added
        numwann : bool
            If True, the num_wann line is added
        basis : bool
            If True, the basis for each projection is also printed (zaxis, xaxis)

        Returns
        -------
        str
            The string for the wannier90 input file
        """
        positions = self.get_positions()
        if mod1:
            positions = positions % 1
        string = ""
        if numwann:
            string += f"num_wann = {self.num_wann}\n"
        if beginend:
            string += "begin projections\n"
        for p in self.projections:
            string += p.write_wannier90(mod1=mod1)
        if beginend:
            string += "end projections\n"
        return string

    def write_with_multiplicities(self, multiplicities=None, orbit=False):
        """
        return a string describing which projections are taken and how many times(if not zero)

        Parameters
        ----------
        multiplicity : np.ndarray(shape=(num_projections), dtype=int)
            The multiplicity of each projection
        orbit : bool
            If True, the orbit of the wyckoff position is also printed

        """
        if multiplicities is None:
            multiplicities = np.ones(self.num_proj, dtype=int)
        assert len(multiplicities) == self.num_proj
        breakline = "-" * 80 + "\n"

        string = breakline
        num_wann = 0
        for m, p in zip(multiplicities, self.projections):
            assert m >= 0, f"multiplicity {m} should be non-negative"
            if m > 0:
                string += f"{m}  X  | {p.str_short}  \n"
                num_wann += m * p.num_wann
                if orbit:
                    string += p.wyckoff_position.orbit_str() + "\n"
        string += f"total number of Wannier functions = {num_wann}\n"
        string += breakline
        return string

    def get_combination(self, multiplicities, dcopy=True):
        """
        get the combination of projections

        Parameters
        ----------
        multiplicities : np.ndarray(shape=(num_projections), dtype=int)
            The multiplicity of each projection

        Returns
        -------
        ProjectionsSet
            The projections set with the given multiplicities
        """
        assert len(multiplicities) == self.num_proj
        new_projections = []
        for m, p in zip(multiplicities, self.projections):
            assert m >= 0, f"multiplicity {m} should be non-negative"
            for _ in range(m):
                new_projections.append(p)
        if dcopy:
            new_projections = [copy.deepcopy(p) for p in new_projections]
        return ProjectionsSet(projections=new_projections)


    def maximize_distance(self, r0=1):
        rot, trans = self.map_free_vars
        num_free_vars = self.num_free_vars
        real_lattice = self.projections[0].wyckoff_position.spacegroup.Lattice
        same_site = np.eye(self.num_points, dtype=bool)
        # not_same_site = np.logical_not(same_site)
        repulsive_potential = RepulsivePotential(rotation=rot, translation=trans,
                                                 weights=self.num_wann_per_site_list,
                                                 same_site=same_site,
                                                 r0=r0, real_lattice=real_lattice)
        jit_potential = jjit(repulsive_potential.potential_jax)

        if num_free_vars > 0:
            free_var_values = self.free_var_values
            logger.info(f"starting minimization with free vars {free_var_values} ")
            logger.info(f"starting potential {jit_potential(free_var_values)}")
            logger.info(f"minimal distance {self.get_min_distance()}")
            res = jminimize(jit_potential, free_var_values, method='BFGS')
            v = res.x
            logger.info(f"minimized free vars {v}")
            logger.info(f"minimized potential {jit_potential(v)}")
        else:
            v = jnp.zeros(0)
        pot = jit_potential(v)
        self.free_var_values = v
        self.potential = pot
        logger.info(f"minimal distance {self.get_min_distance()}")
        logger.info(f"positions\n {self.get_positions().round(4)}")
        logger.info(f"distances\n {self.get_distances().round(2)}")

    @property
    def free_var_values(self):
        return np.hstack([proj.wyckoff_position.free_var_values for proj in self.projections])

    @free_var_values.setter
    def free_var_values(self, value):
        start = 0
        for proj in self.projections:
            end = start + proj.wyckoff_position.num_free_vars
            proj.wyckoff_position.free_var_values = value[start:end]
            start = end


    def get_orbitals_info(self):
        orb_info = OrbitalsInfo(spinor=self.spinor)
        for p in self.projections:
            orb_info += p.get_orbitals_info()
        return orb_info

    def get_proj_gk(self, igk, bessel=None):
        return get_proj_gk(igk=igk,
                           orb_info=self.get_orbitals_info(),
                           rec_latt=self.reciprocal_lattice,
                           unit_cell_volume=self.unit_cell_volume,
                           bessel=bessel)

    def get_proj_gk_ecut(self, k_reduced, ecut):
        from irrep.gvectors import calc_gvectors
        igall, Eg = calc_gvectors(K=k_reduced,
                                  RecLattice=self.reciprocal_lattice,
                                    Ecut=ecut)
        return igall, Eg, self.get_proj_gk(igall, bessel=Eg)


class RepulsivePotential:

    """
    A class to store the repulsive potential between the projections

    Parameters
    ----------
    rotation : np.ndarray(shape=(n_points, 3, nfree_vars), dtype=float)
        The rotation matrices to get the symmetry operations
    translation : np.ndarray(shape=(n_points, 3), dtype=float)
        The translation vectors of the symmetry operations
    weights : np.ndarray(shape=(n_points,), dtype=float)
        The weights of the symmetry operations
    same_site : np.ndarray(shape=(n_points, n_points), dtype=bool)

    """

    def __init__(self, rotation, translation,
                 weights=None, same_site=None,
                 r0=1, real_lattice=jnp.eye(3), max_G_r0=5):
        assert rotation.ndim == 3, f"rotation.ndim = {rotation.ndim}, should be 3"
        assert translation.ndim == 2, f"translation.ndim = {translation.ndim}, should be 2"
        assert rotation.shape[0] == translation.shape[0], f"rotation.shape = {rotation.shape}, translation.shape = {translation.shape}"
        # print ("rotation",repr(rotation))
        # print ("translation",repr(translation))
        if weights is None:
            weights = np.ones(rotation.shape[0])
        else:
            weights = np.array(weights)
            assert weights.ndim == 1
            assert weights.shape[0] == rotation.shape[0], f"weights.shape = {weights.shape}, rotation.shape = {rotation.shape}, weights = {weights}"
        self.weights = weights[:, None] * weights[None, :]
        if same_site is None:
            same_site = np.eye(self.weights.shape[0], dtype=bool)
        else:
            assert same_site.shape == self.weights.shape
        self.weights[same_site] = 0
        self.rotation = jnp.array(rotation)
        self.translation = jnp.array(translation)
        self.num_free_vars = self.rotation.shape[2]
        # free_vars_random = jnp.random.rand(self.num_free_vars)
        num_pos = self.rotation.shape[0]
        assert self.rotation.shape[0] == self.translation.shape[0]
        real_lattice = np.array(real_lattice) / abs(np.linalg.det(real_lattice))**(1 / 3)
        reciprocal_lattice = np.linalg.inv(real_lattice).T
        # print (f"reciprocal_lattice = {reciprocal_lattice}, {np.linalg.det(reciprocal_lattice)}")
        r0 = r0 / num_pos**(1 / 3)
        maxG = 10
        max_mod_G = max_G_r0 / r0
        G = np.array([[i, j, k]
                      for i in range(-maxG, maxG + 1)
                      for j in range(-maxG, maxG + 1)
                      for k in range(-maxG, maxG + 1)])
        g = np.linalg.norm(G @ reciprocal_lattice, axis=1)
        select = g <= max_mod_G
        self.G = jnp.array(G[select])
        g = g[select]
        self.Ug = jnp.exp(-g**2 * r0**2 / 2.0)

    def potential_jax(self, free_vars):
        V = (self.rotation @ free_vars + self.translation) % 1
        diff = (V[None, :] - V[:, None])
        return jnp.sum((jnp.cos(2 * np.pi * jnp.dot(diff, self.G.T)) @ self.Ug) * self.weights)


def get_orbit(spacegroup, p, tol=1e-5):
    """
    Get the orbit of a point p under the symmetry operations of a structure.

    Parameters
    ----------
    spacegroup : irrep.spacegroup.SpaceGroup
        The spacegroup of the structure.
    p : np.ndarray(shape=(3,), dtype=float)
        Point for which to calculate the orbit in the reduced coordinates.

    Returns
    -------
    UniqueListMod1 of np.ndarray(shape=(3,), dtype=float)
        The orbit of v under the symmetry operations of the structure.
    """
    return UniqueListMod1([symop.transform_r(p) % 1 for symop in spacegroup.symmetries], tol=tol)


def check_orbit(spacegroup, positions, tol=1e-5):
    """
    check if the positions are in the same orbit of the spacegroup

    Parameters
    ----------
    spacegroup : irrep.spacegroup.SpaceGroup
        The spacegroup of the structure.
    positions : np.ndarray(shape=(N,3), dtype=float)
        Points which are checked to transform into each other under the symmetry operations.

    Returns
    -------
    bool
        True if the points are in the same orbit, False otherwise.
    """
    orbit = get_orbit(spacegroup, positions[0], tol=tol)
    for p in positions[1:]:
        if p not in orbit:
            return False
    return True


def orbit_and_rottrans(spacegroup, p):
    """
    Get the orbit of a point p under the symmetry operations of a structure.
    and the corresponding rotation matrices and translation vectors.

    Parameters
    ----------
    spacegroup : irrep.spacegroup.SpaceGroup
        The spacegroup object.
    p : np.ndarray(shape=(3,), dtype=float)
        Point for which to calculate the orbit in the reduced coordinates.

    Returns
    -------
    np.ndarray(shape=(N, 3)
        The orbit of v under the symmetry operations of the structure.
    np.ndarray(shape=(N, 3, 3)
        The rotation matrices of the symmetry operations
    np.ndarray(shape=(N, 3)
        The translation vectors of the symmetry operations
    """
    orbit = get_orbit(spacegroup, p)
    ind_oper = orbit.appended_indices
    rotations = []
    translations = []
    for i in ind_oper:
        symop = spacegroup.symmetries[i]
        rotations.append(symop.rotation)
        translations.append(symop.translation)
    return np.array(orbit), np.array(rotations), np.array(translations)


def read_xzaxis(xaxis, zaxis):
    if zaxis is not None:
        zaxis = np.array(zaxis)
        assert zaxis.shape == (3,), f"zaxis should be a 3-vector, not an array of {zaxis.shape}"
        assert np.linalg.norm(zaxis) > 1e-3, f"zaxis should be a non-zero vector, found length {np.linalg.norm(zaxis)}"
        zaxis = zaxis / np.linalg.norm(zaxis)
    if xaxis is not None:
        xaxis = np.array(xaxis)
        assert xaxis.shape == (3,), f"xaxis should be a 3-vector, not an array of {xaxis.shape}"
        assert np.linalg.norm(xaxis) > 1e-3, f"xaxis should be a non-zero vector, found length {np.linalg.norm(xaxis)}"
        xaxis = xaxis / np.linalg.norm(xaxis)

    match (xaxis, zaxis):
        case (None, None):
            return np.eye(3, dtype=float)
        case (None, _):
            xaxis = get_perpendicular_coplanar_vector(zaxis, np.array([1, 0, 0]))
        case (_, None):
            zaxis = get_perpendicular_coplanar_vector(xaxis, np.array([0, 0, 1]))
        case (_, _):
            assert np.abs(np.dot(xaxis, zaxis)) < 0.99, f"xaxis and zaxis should not be parallel, found dot product of normalized vectors : {np.dot(xaxis, zaxis)}"
            yaxis = np.cross(zaxis, xaxis)
            yaxis = yaxis / np.linalg.norm(yaxis)
            xaxis_new = np.cross(yaxis, zaxis)
            if np.linalg.norm(xaxis_new - xaxis) > 1e-3:
                logger.warning(f"xaxis and zaxis are not perpendicular, changing xaxis from {xaxis} to {xaxis_new}, to be in the same plane as zaxis and the old xaxis")
            xaxis = xaxis_new

    yaxis = np.cross(zaxis, xaxis)
    return np.array([xaxis, yaxis, zaxis])



def get_perpendicular_coplanar_vector(a, b):
    """return a vector c perpendicular to a and coplanar with both a and b and such that (b.c)>0

    Parameters
    ----------
    a : np.ndarray(3,)
        The first vector
    b : np.ndarray(3,)
        The second vector

    Returns
    -------
    np.ndarray(3,)
        The perpendicular vector(normalized)
    """
    c = np.cross(a, b)
    if np.linalg.norm(c) > 1e-5:
        c = np.cross(c, a)
        return c / np.linalg.norm(c)
    else:
        raise ValueError(f"the vectors {a} and {b} are collinear, their cross product is {c}, norm {np.linalg.norm(c)}")


def find_distance_periodic(positions, real_lattice, max_shift=2):
    """
    find the distances between the pairs of atoms in a list of positions
    the distance to the closest image in the periodic lattice is returned

    Parameters
    ----------
    positions : np.ndarray( (num_atoms,3), dtype=float)
        The list of atomic positions in reduced coordinates.
    real_lattice : np.ndarray((3,3), dtype=float)
        The lattice vectors.

    Returns
    -------
    np.ndarray( (num_atoms,num_atoms), dtype=float)
        The distance between the pairs atoms.
    """
    if len(positions) == 0:
        return np.array([[np.inf]])
    positions = np.array(positions) % 1
    shifts = get_shifts(max_shift)
    diff = positions[:, None, None, :] - positions[None, :, None, :] + shifts[None, None, :, :]
    metric = real_lattice @ real_lattice.T
    prod = cached_einsum('ijla,ab,ijlb->ijl', diff, metric, diff)

    rng = np.arange(len(positions))
    prod[rng, rng, 0] = np.inf  # distance to itself is not interesting, so the distance to its nearest image is counted

    distances2 = np.min(prod, axis=2)
    return np.sqrt(distances2)


def get_proj_gk(igk, orb_info, rec_latt, unit_cell_volume, bessel=None):
    if bessel is None:
        bessel = Bessel_j_radial_int()
    expgk = np.exp(-2j * np.pi * (orb_info.positions @ igk.T))
    gk = igk @ rec_latt
    prj = []
    projector_dict = {}
    for orb, basis, radial_nodes, spread_factor in zip(orb_info.orbitals, orb_info.basises, orb_info.radial_nodes, orb_info.spread_factors):
        if spread_factor not in projector_dict:
            projector_dict[spread_factor] = Projector(gk, bessel, spread_factor=spread_factor)
        projector = projector_dict[spread_factor]
        prj.append(projector(orb, basis, radial_nodes))
    return np.array(prj) * expgk / np.sqrt(unit_cell_volume)
