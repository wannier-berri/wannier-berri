
import numpy as np
from .chk import CheckPoint
from .unk import UNK
from .spn import SPN
from .xxu import UIU, UHU, SIU, SHU
from .amn import AMN
from .mmn import MMN
from .eig import EIG
from .win import WIN
from .oam import OAM
from .bkvectors import BKVectors
from ..cached_einsum import cached_einsum
import datetime
from functools import cached_property
from copy import copy
import os
import logging
logger = logging.getLogger(__name__)
logger = logging.getLogger(__name__)



FILES_CLASSES = {'win': WIN,
                'eig': EIG,
                'mmn': MMN,
                'amn': AMN,
                'uiu': UIU,
                'uhu': UHU,
                'siu': SIU,
                'shu': SHU,
                'spn': SPN,
                'unk': UNK,
                'bkvec': BKVectors,
                'chk': CheckPoint,
                'oam': OAM
                }


class WannierData:
    """A class to read all input files of wannier90, or create the corresponding data from 
    a bandstructure object, and to store them in a way that they can be easily accessed and used 
    to create the Wannier functions or System_R from them.

    Parameters
    ----------
        seedname : str
            the prefix of the file (including relative/absolute path, but not including the extensions, like ``.chk``, ``.mmn``, etc)
        formatted : tuple[str]
            list of files which should be read as formatted files (uHu, uIu, etc)
        read_chk : bool
            if True, read the :class:`~wannierberri.w90files.CheckPoint` file,
            otherwise create a bare :class:`~wannierberri.w90files.CheckPoint` object and prepare for wannierisation
        kmesh_tol : float
            see :class:`~wannierberri.w90files.CheckPoint`
        bk_complete_tol : float
            see :class:`~wannierberri.w90files.CheckPoint`

    Attributes
    ----------
    chk : :class:`~wannierberri.w90files.CheckPoint` 
    seedname : str
        the prefix of the file (including relative/absolute path, but not including the extensions, like ``.chk``, ``.mmn``, etc)
    wannierised : bool
        if True, the data is already wannierised (so, it can be used to create a system object)
    formatted_list : list(str)
        list of files which should be read as formatted files (uHu, uIu, etc)
    _files : dict(str, :class:`~wannierberri.w90files.W90_file`)
        the dictionary containing the files, with the keys being the file names 
        (e.g. ``mmn``, ``eig``, etc) and the values being the corresponding file objects 
        (e.g. :class:`~wannierberri.w90files.MMN`, :class:`~wannierberri.w90files.EIG`, etc)
    """
    # todo :  rotate uHu and spn
    # todo : symmetry

    def __init__(self, ):
        self.bands_were_selected = False
        self.irreducible = False
        self.wannierised = False
        self._files = {}

    @classmethod
    def from_bandstructure(cls, bandstructure,
                          seedname="wannier90",
                          files=("mmn", "eig", "amn", "symmetrizer", "bkvec"),
                          projections=None,
                          unk_grid=None,
                          normalize=True,
                          irreducible=None,
                          ecut_sym=100,
                          unitary_params=None,
                          mp_grid=None,
                          irred_bk_only=True,
                          include_paw=True,
                          include_pseudo=True,
                          l_list=None,
                          paw_setups=None,
                          oam_paw_overlap=False,
                          bkvec=None):
        """
        Create a WannierData object from a bandstructure object

        Parameters
        ----------
        bandstructure : `irrep.bandstructure.BandStructure`
            the bandstructure object contself.data = np.array(data)aining the kpoints, lattice, and number of bands
        seedname : str
            the prefix of the file (including relative/absolute path, but not including the extensions, like `.chk`, `.mmn`, etc) 
        files : tuple(str)
            the list of files to be created. Possible values are 'mmn', 'eig', 'amn', 'symmetrizer', 'unk'
        projections : `~wannierberri.symmetry.projections.ProjectionSet`
            the projections to be used for the AMN and symmetrizer files.
        unk_grid : tuple(int)
            the grid to be used for the UNK file. If None, the grid is calculated from the g-vectors
        normalize : bool
            if True, the wavefunctions are normalized to have unit norm.

        Returns
        -------
        WannierData
            the WannierData object containing the files specified in `files`

        """
        from .utility import grid_from_kpoints
        self = cls()
        logger.debug("got irreducible=%s, mp_grid=%s, seedname=%s, files=%s,  projections=%s, unk_grid=%s, normalize=%s", irreducible, mp_grid, seedname, files, projections, unk_grid, normalize)
        if irreducible is None:
            from irrep.utility import grid_from_kpoints as grid_from_kpoints_irrep
            kpt_red = np.array([KP.K  for KP in bandstructure.kpoints])
            # logger.info(f"kpt_red={kpt_red}")
            grid, selected_kpoints = grid_from_kpoints_irrep(kpt_red, grid=None, allow_missing=True)
            logger.debug("detected grid=%s, selected_kpoints=%s", grid, selected_kpoints)
            if len(selected_kpoints) < np.prod(grid):
                logger.warning("detected grid %s od %s kpoints, "
                              "but only %s kpoints are available."
                              "assuming that only irreducible kpoints are needed.", grid, np.prod(grid), len(selected_kpoints))
                irreducible = True
            else:
                irreducible = False
        self.irreducible = irreducible
        logger.debug("self.irreducible=%s", self.irreducible)


        self.seedname = copy(seedname)

        if self.irreducible:
            if "symmetrizer" not in files:
                logger.warning("irreducible=True, but symmetrizer is not requested. Adding it automatically")
                files = list(files) + ["symmetrizer"]

        if "symmetrizer" in files:
            from ..symmetry.sawf import SymmetrizerSAWF
            symmetrizer = SymmetrizerSAWF.from_irrep(bandstructure,
                                                     grid=mp_grid,
                                                     irreducible=irreducible,
                                                     ecut=ecut_sym,
                                                     unitary_params=unitary_params,)
            if projections is not None:
                symmetrizer.set_D_wann_from_projections(projections)
            self.set_symmetrizer(symmetrizer)
        else:
            symmetrizer = None

        if self.has_symmetrizer:
            kpt_red = self.symmetrizer.kpoints_all
            mp_grid = self.symmetrizer.grid
            if hasattr(self.symmetrizer, "selected_kpoints"):
                selected_kpoints = self.symmetrizer.selected_kpoints
            else:
                selected_kpoints = np.arange(bandstructure.num_k)
        else:
            kpt_red = np.array([kp.k for kp in bandstructure.kpoints])
            mp_grid = grid_from_kpoints(kpt_red)
            selected_kpoints = None
        if irreducible:
            kptirr = self.symmetrizer.kptirr
            # kpt_from_kptirr_isym = self.symmetrizer.kpt_from_kptirr_isym
            # kpt2kptirr = self.symmetrizer.kpt2kptirr
            NK = np.prod(mp_grid)
        else:
            irred_bk_only = False
            kptirr = None
            # kpt_from_kptirr_isym = None
            # kpt2kptirr = None
            NK = None
        kwargs_bandstructure = {"selected_kpoints": selected_kpoints,
                                "kptirr": kptirr,
                                "NK": NK}

        if bkvec is None:
            if os.path.exists(seedname + ".nnkp"):
                bkvec = BKVectors.from_nnkp(seedname + ".nnkp",
                                            kmesh_tol=1e-5,
                                            bk_complete_tol=1e-5,
                                            kptirr=kptirr,
                                            real_lattice=bandstructure.lattice)
            else:
                bkvec = BKVectors.from_kpoints(recip_lattice=bandstructure.RecLattice,
                                            mp_grid=mp_grid,
                                            kpoints_red=kpt_red,
                                            kptirr=kptirr)
        self.set_file('bkvec', bkvec)

        chk = CheckPoint(real_lattice=bandstructure.lattice,
                         num_wann=0,
                         num_bands=bandstructure.num_bands,
                         kpt_red=kpt_red,
                         mp_grid=mp_grid,)
        self.set_file('chk', chk)

        if "eig" in files:
            eig = EIG.from_bandstructure(bandstructure=bandstructure,
                                         **kwargs_bandstructure)
            self.set_file('eig', eig)
        if "amn" in files:
            amn = AMN.from_bandstructure(bandstructure=bandstructure,
                                         projections=projections,
                                         normalize=normalize,
                                         **kwargs_bandstructure)
            self.set_file('amn', amn)
        if "mmn" in files:
            mmn = MMN.from_bandstructure(bandstructure=bandstructure,
                                         normalize=normalize,
                                         symmetrizer=symmetrizer,
                                         irred_bk_only=irred_bk_only,
                                         irreducible=self.irreducible,
                                         include_paw=include_paw,
                                         include_pseudo=include_pseudo,
                                         bkvec=bkvec,
                                         **kwargs_bandstructure)
            self.set_file('mmn', mmn)
        if "spn" in files:
            spn = SPN.from_bandstructure(bandstructure=bandstructure,
                                         normalize=normalize,
                                         **kwargs_bandstructure)
            self.set_file('spn', spn)
        if "oam" in files:
            oam = OAM.from_bandstructure(bandstructure=bandstructure,
                                         l_list=l_list,
                                         paw_setups=paw_setups,
                                         paw_overlap=oam_paw_overlap,
                                         **kwargs_bandstructure)
            self.set_file('oam', oam)
        # TODO : use a cutoff ~100eV for symmetrizer
        if "unk" in files:
            unk = UNK.from_bandstructure(bandstructure=bandstructure,
                                         normalize=normalize,
                                         grid_size=unk_grid,
                                         **kwargs_bandstructure)
            self.set_file('unk', unk)
        return self

    def set_projections(self,
                        projections,
                        bandstructure,
                        normalize=True,
                        all_kpoints=False,):
        """
        Set the projections of the system, and update the symmetrizer and amn files accordingly

        Parameters
        ----------
        projections : `~wannierberri.symmetry.projections.ProjectionSet`
            the projections to be used for the AMN and symmetrizer files.
        """
        from ..symmetry.projections import ProjectionsSet
        projectionsSet = ProjectionsSet(projections)
        kwargs = {}
        if self.has_symmetrizer:
            self.symmetrizer.set_D_wann_from_projections(projectionsSet)
            if not all_kpoints:
                kwargs["kptirr"] = self.symmetrizer.kptirr
                kwargs["NK"] = self.symmetrizer.NK
            kwargs["selected_kpoints"] = self.symmetrizer.selected_kpoints
        logger.debug("Setting AMN with kwargs=%s", kwargs)
        amn = AMN.from_bandstructure(bandstructure=bandstructure,
                            projections=projectionsSet,
                            normalize=normalize,
                            **kwargs)
        logger.debug("AMN file created with NK=%s", amn.NK)
        if self.bands_were_selected:
            amn.select_bands(selected_bands=self.selected_bands)
        self.set_file('amn', amn, overwrite=True, allow_selected_bands=True)
        self.wannierised = False
        if self.has_file("chk"):
            self.chk.num_wann = projectionsSet.num_wann
            self.chk.wannier_centers_cart = projectionsSet.wannier_centers_cart
            self.chk.wannier_spreads = np.array([666] * projectionsSet.num_wann)
            if hasattr(self.chk, 'v_matrix'):
                del self.chk.v_matrix


    @classmethod
    def from_gpaw(cls,
                  calculator,
                  seedname="wannier",
                  files=("mmn", "eig", "amn", "symmetrizer"),
                  projections=None,
                  unk_grid=None,
                  normalize=True,
                  irreducible=None,
                  irred_bk_only=True,
                  include_paw=True,
                  include_pseudo=True,
                  select_grid=None,
                  ecut_sym=200,
                  ecut_pw=200,
                  spin_channel=0,
                  spacegroup=None,
                  mp_grid=None,
                  bkvec=None,
                  include_TR=True,
                  unitary_params=dict(error_threshold=0.1,
                                      warning_threshold=0.01,
                                      nbands_upper_skip=8),
                  return_bandstructure=False,
                  oam_paw_overlap=False,
                  return_paw=False,
                  use_disk=False,
                  IBstart=None,
                  IBend=None,
                  verbosity=0,
                  legacy_gpaw=None,):
        from irrep.bandstructure import BandStructure
        args_bandstructure = dict(calculator_gpaw=calculator,
                                  legacy_gpaw=legacy_gpaw,
                                  Ecut=ecut_pw,
                                  select_grid=select_grid,
                                  read_paw=("mmn" in files) or return_paw,
                                  irreducible=irreducible,
                                  spin_channel=spin_channel,
                                  spacegroup=spacegroup,
                                  verbosity=verbosity,
                                  include_TR=include_TR,
                                  IBstart=IBstart,
                                  IBend=IBend,
                                  store_paw=use_disk
                                  )
        try:
            # irrep-3
            bandstructure = BandStructure.from_gpaw(**args_bandstructure)
        except AttributeError as e:
            # irrep<3
            logger.warning("Failed to create BandStructure.from_gpaw(): %s probably because of irrep version < 3. Trying BandStructure(code='gpaw', ...) instead", e)
            bandstructure = BandStructure(code="gpaw", **args_bandstructure)

        if 'oam' in files:
            try:
                setups = calculator.dft.setups
            except AttributeError:
                setups = calculator.wfs.setups
            l_list = [l for setup in setups for l in setup.l_j]
            paw_setups = []
            for setup in setups:
                S_jj = None
                if oam_paw_overlap:  # radial overlap of the partial waves inside the largest cut-off radius
                    rgd = setup.rgd
                    gc = int(np.searchsorted(rgd.r_g, max(setup.rcut_j)))
                    phi_jg = setup.data.phi_jg
                    w_g = rgd.r_g[:gc] ** 2 * rgd.dr_g[:gc]
                    S_jj = np.array([[np.sum(p1[:gc] * p2[:gc] * w_g) for p2 in phi_jg] for p1 in phi_jg])
                paw_setups.append((list(setup.l_j), list(setup.n_j), S_jj))
        else:
            l_list = None
            paw_setups = None

        files_from_bandstructure = [f for f in files if f not in ["soc"]]
        self = cls.from_bandstructure(bandstructure,
                                seedname=seedname,
                                files=files_from_bandstructure,
                                projections=projections,
                                unk_grid=unk_grid,
                                normalize=normalize,
                                irreducible=irreducible,
                                ecut_sym=ecut_sym,
                                mp_grid=mp_grid,
                                unitary_params=unitary_params,
                                irred_bk_only=irred_bk_only,
                                include_paw=include_paw,
                                include_pseudo=include_pseudo,
                                bkvec=bkvec,
                                l_list=l_list,
                                paw_setups=paw_setups,
                                oam_paw_overlap=oam_paw_overlap,
                                )
        if return_bandstructure:
            if not return_paw:
                bandstructure.kpoints_paw = None
            return self, bandstructure
        else:
            return self

    @classmethod
    def from_npz(cls,
                seedname="wannier90",
                files=None,
                ignore_missing_files=True,
                irreducible=False,
                allow_pickle=True):
        self = cls()
        self.seedname = copy(seedname)
        if files is None:
            if ignore_missing_files:
                files = ("mmn", "eig", "amn", "uiu", "uhu", "siu", "shu", "spn", "unk", "symmetrizer", "bkvec", "chk")
            else:
                raise ValueError("files should be specified if ignore_missing_files is False")
        files = [f.lower() for f in files]
        if set(["mmn", "uhu", "uiu", "shu", "siu"]).intersection(set(files)):
            if "bkvec" not in files:
                files.append("bkvec")
        logger.debug("files = %s", files)
        for f in files:
            logger.debug("Trying to read file %s from npz %s.%s.npz", f, seedname, f)
            try:
                if f == "symmetrizer":
                    from ..symmetry.sawf import SymmetrizerSAWF
                    filepath = seedname + ".sawf.npz"
                    val = SymmetrizerSAWF.from_npz(filepath, allow_pickle=allow_pickle)
                elif f in ["mmn_ud", "mmn_du"]:
                    from .mmn import MMN
                    filepath = seedname + "." + f + ".npz"
                    val = MMN.from_npz(filepath, allow_pickle=allow_pickle)
                elif f in FILES_CLASSES:
                    cls = FILES_CLASSES[f]
                    filepath = seedname + "." + cls.extension + ".npz"
                    val = cls.from_npz(filepath, allow_pickle=allow_pickle)
                else:
                    raise ValueError(f"file {f} is not a valid w90 file")
                logger.info(f"setting file {f} from npz {filepath} as {val}")
                self.set_file(f, val=val)
            except FileNotFoundError as e:
                if ignore_missing_files:
                    logger.warning("file %s not found, cannot read %s file (%s).\n Set it manually, if needed", filepath, f, e)
                else:
                    raise FileNotFoundError(f"Missing required npz file: {filepath} ({e}). aborting")
        for f in self._files:
            ff = self.get_file(f)
            if f == "symmetrizer":
                continue
            if f == "chk":
                if hasattr(ff, "v_matrix") and ff.v_matrix is not None:
                    nkeys = len(ff.v_matrix.keys())
                    NK = ff.num_kpts
                else:
                    continue
            elif f == "bkvec":
                nkeys1 = len(ff.neighbours.keys())
                nkeys = len(ff.G.keys())
                assert nkeys1 == nkeys, "number of keys in G and neighbours is different"
                NK = ff.NK
            elif f == "win":
                nkeys = 0
                NK = 0
            else:
                nkeys = len(ff.data.keys())
                NK = ff.NK
            if nkeys < NK:
                logger.warning("file %s cntains %s k-points less than NK (%s) , "
                              "so we assume the files contain only on irreducible k-points", f, nkeys, NK)
                irreducible = True
        self.irreducible = irreducible
        return self


    def to_npz(self,
               seedname=None,
               files=None,
               compressed=True
               ):
        if seedname is None:
            seedname = self.seedname
        directory = os.path.dirname(seedname).strip()
        if len(directory) > 0:
            os.makedirs(directory, exist_ok=True)
        if files is None:
            files = self._files.keys()
        for f in files:
            if f in self._files:
                val = self.get_file(f)
                val.to_npz(str(seedname) + "." + val.extension + ".npz", compressed=compressed)
            else:
                logger.warning("file %s is not set, cannot write to npz", f)



    @property
    def num_kpts(self):
        """
        Returns the number of k-points in the system
        """
        return self.chk.num_kpts

    @property
    def kptirr_system(self):
        """
        Returns the list of kptirr to iterate for construction of the system, nad the weight for each kptirr

        Returns
        -------
        kptirr : list of int
            the list of kptirr to iterate for construction of the system
        weight : list of float
            the weight for each kptirr
        """
        if not self.irreducible:
            return np.arange(self.num_kpts), np.ones(self.num_kpts)
        kptirr = self.symmetrizer.kptirr
        weight = self.symmetrizer.kptirr_weights
        return kptirr, weight

    @classmethod
    def from_w90_files(cls, seedname="wannier90",
                     formatted=tuple(),
                     files=tuple(),
                     bkvec=None,
                     npar=None,
                     readnnkp=True
                     ):
        """Create WannierData from Wannier90 files.

        Parameters
        ----------
        readnnkp : bool or None
            If ``True``, use the ``.nnkp`` file to construct the B-vectors when
            it is available. The reciprocal lattice is always reconstructed
            from the direct lattice in the checkpoint or ``.win`` file. If
            ``False``, construct the B-vectors entirely from the checkpoint.
        """
        self = cls()
        self.seedname = copy(seedname)
        formatted = [s.lower() for s in formatted]
        self.formatted_list = formatted

        _read_files_loc = [f.lower() for f in files]
        assert 'win' in _read_files_loc or 'chk' in _read_files_loc, "either 'win' or 'chk' should be in readfiles"
        if 'win' in _read_files_loc:
            win = WIN.from_w90_file(seedname=seedname)
            self.set_file('win', win)
            _read_files_loc.remove('win')
        if 'chk' in _read_files_loc:
            self.set_chk(read=True)
            _read_files_loc.remove('chk')
        else:
            self.set_chk(read=False)

        if bkvec is None:
            if readnnkp:
                if self.has_file('chk'):
                    real_lattice_loc = self.chk.real_lattice
                elif self.has_file('win'):
                    real_lattice_loc = self.win.lattice
                else:
                    real_lattice_loc = None
                bkvec = BKVectors.from_nnkp(seedname + ".nnkp",
                                            kmesh_tol=1e-5,
                                            bk_complete_tol=1e-5,
                                            real_lattice=real_lattice_loc)
            else:
                assert self.has_file('chk'), "chk file should be read before to generate bkvec, if nnkp file is not read"
                bkvec = BKVectors.from_kpoints(recip_lattice=self.chk.recip_lattice,
                                            mp_grid=self.chk.mp_grid,
                                            kpoints_red=self.chk.kpt_red)
        self.set_file('bkvec', bkvec)
        if 'mmn' in _read_files_loc:
            mmn = MMN.from_w90_file(seedname=seedname, bkvec=bkvec, npar=npar)
            self.set_file('mmn', mmn)
            _read_files_loc.remove('mmn')
        for f in _read_files_loc:
            if f not in FILES_CLASSES:
                logger.warning("file %s is not a valid Wannier file, skipping it", f)
                continue
            kwargs_w90 = {}
            if f in ['uhu', 'uiu', 'shu', 'siu']:
                assert self.has_file('mmn'), "cannot read uHu/uIu/sHu/sIu without mmn file"
                assert self.has_file('bkvec'), "cannot read uHu/uIu/sHu/sIu without bkvec file"
                assert self.has_file('chk'), "cannot read uHu/uIu/sHu/sIu without chk file"
                kwargs_w90['bk_reorder'] = self.get_file('mmn').bk_reorder
            if f in ["spn", "uhu", "uiu", "shu", "siu", ]:
                kwargs_w90['formatted'] = f in self.formatted_list
            if f in ["mmn", "amn"]:
                kwargs_w90['npar'] = npar
            val = FILES_CLASSES[f].from_w90_file(seedname=seedname, **kwargs_w90)
            self.set_file(f, val=val)
        return self

    @property
    def num_wann(self):
        return self.chk.num_wann

    @property
    def mp_grid(self):
        return self.chk.mp_grid

    @property
    def kpt_red(self):
        """ Returns the k-points or the grid in lattice coordinates
        """
        return self.chk.kpt_red

    @cached_property
    def atomic_positions_red(self):
        """
        Returns the atomic positions in reduced coordinates
        """
        if not hasattr(self, "_atomic_positions_red"):
            win = self.get_file("win")
            if "atoms_frac" in win:
                self._atomic_positions_red = win.atoms_frac
            elif "atoms_cart" in win:
                self._atomic_positions_red = win.atoms_cart @ np.linalg.inv(win.lattice)
            self._atomic_positions_red = win.atomic_positions
        return self.chk.atomic_positions_red

    def set_atomic_positions_red(self, atomic_positions_red):
        self._atomic_positions_red = atomic_positions_red

    def get_spacegroup(self):
        """
        Get the spacegroup of the system from the symmetrizer object
        if the symmetrizer is not set return None

        Returns
        -------
        `~irrep.spacegroup.SpaceGroupBare`
            the spacegroup of the system
        """
        if self.has_file('symmetrizer') and self.symmetrizer is not None:
            return self.symmetrizer.spacegroup
        else:
            return None

    def set_symmetrizer(self, symmetrizer=None,
                        overwrite=False,
                        allow_selected_bands=False):
        """
        Set the symmetrizer of the system

        Parameters
        ----------
        symmetrizer : `~wanierberri.symmetry.symmetrizer_sawf.SymmetrizerSAWF`
            the symmetrizer object
        """
        self.set_file("symmetrizer", val=symmetrizer,
                      overwrite=overwrite,
                      allow_selected_bands=allow_selected_bands)

    @property
    def symmetrizer(self):
        """
        Returns the symmetrizer object of the system

        Returns
        -------
        `~wannierberri.symmetry.symmetrizer_sawf.SymmetrizerSAWF`
            the symmetrizer object
        """
        return self.get_file("symmetrizer")

    @property
    def has_symmetrizer(self):
        """
        Check if the symmetrizer is set

        Returns
        -------
        bool
            True if the symmetrizer is set, False otherwise
        """
        return self.has_file("symmetrizer")

    def unset_file(self, key, ignore_missing=False):
        if not self.has_file(key):
            if not ignore_missing:
                raise ValueError(f"cannot unset file `{key}` because it was not set. If you want to avoid this message use ignore_missing=True")
        else:
            del self._files[key]


    def set_file(self, key, val,
                 overwrite=False,
                 allow_selected_bands=False,
                 **kwargs):
        """
        Set the file with the key `key` to the value `val`

        Parameters
        ----------
        key : str
            the key of the file, e.g. 'mmn', 'eig', 'amn', 'uiu', 'uhu', 'siu', 'shu', 'spn'
        val : `~wannierberri.w90files.W90_file`
            the value of the file. If None, the file is read from the disk: then from the w90 file
        overwrite : bool
            if True, overwrite the file if it was already set, otherwise raise an error
        allow_selected_bands : bool
            if True, allow to set the file even if the bands were already selected, otherwise raise an error
        kwargs : dict
            the keyword arguments to be passed to the constructor of the file
            see `~wannierberri.w90files.W90_file`, 
            `~wannierberri.w90files.MMN`, `~wannierberri.w90files.EIG`, `~wannierberri.w90files.AMN`, 
            `~wannierberri.w90files.UIU`, `~wannierberri.w90files.UHU`, `~wannierberri.w90files.SIU`, 
            `~wannierberri.w90files.SHU`, `~wannierberri.w90files.SPN`
            for more details        
        """
        if self.bands_were_selected:
            if allow_selected_bands:
                logger.warning("window was applied, so new added files may be inconsistent with the window. It is your responsibility to check it")
            else:
                raise RuntimeError("window was applied, so new added files may be inconsistent with the window. To allow it, set allow_selected_bands=True (on your own risk)")
        if key == "chk":
            self.set_chk(val=val, read=True, overwrite=overwrite, **kwargs)
            return
        if self.has_file(key):
            if overwrite:
                self.unset_file(key)
                logger.warning("file '%s' was already set, overwriting it", key)
            else:
                raise RuntimeError(f"file '{key}' was already set")
        self.check_conform(key, val)
        if key == 'amn' and self.has_file('chk'):
            self.get_file('chk').num_wann = val.NW
        self._files[key] = val

    def set_uIu_from_mmn(self, overwrite=False):
        assert self.has_file('mmn'), "mmn file should be set before to generate uIu"
        uiu = UIU.from_mmn(mmn=self.mmn)
        self.set_file('uiu', uiu, overwrite=overwrite)

    def set_uHu_from_mmn_eig(self, overwrite=False):
        assert self.has_file('mmn'), "mmn file should be set before to generate uHu"
        assert self.has_file('eig'), "eig file should be set before to generate uHu"
        uhu = UHU.from_mmn_eig(mmn=self.mmn, eig=self.eig)
        self.set_file('uhu', uhu, overwrite=overwrite)

    def set_sIu_from_mmn_spn(self, overwrite=False):
        assert self.has_file('mmn'), "mmn file should be set before to generate sIu"
        assert self.has_file('spn'), "spn file should be set before to generate sIu"
        siu = SIU.from_mmn_spn(mmn=self.mmn, spn=self.spn)
        self.set_file('siu', siu, overwrite=overwrite)

    def set_sHu_from_mmn_eig_spn(self, overwrite=False):
        assert self.has_file('mmn'), "mmn file should be set before to generate sHu"
        assert self.has_file('eig'), "eig file should be set before to generate sHu"
        assert self.has_file('spn'), "spn file should be set before to generate sHu"
        shu = SHU.from_mmn_eig_spn(mmn=self.mmn, eig=self.eig, spn=self.spn)
        self.set_file('shu', shu, overwrite=overwrite)

    def has_file(self, key):
        """
        Check if the file with the key `key` is set

        Parameters
        ----------
        key : str
            the key of the file, e.g. 'mmn', 'eig', 'amn', 'uiu', 'uhu', 'siu', 'shu', 'spn'

        Returns
        -------
        bool
            True if the file is set, False otherwise
        """
        return key in self._files

    def set_chk(self, val=None, kmesh_tol=1e-7, bk_complete_tol=1e-5, read=False, overwrite=False):
        if not overwrite and self.has_file("chk"):
            raise RuntimeError("chk file was already set")
        if val is None:
            if read:
                val = CheckPoint.from_w90_file(self.seedname, kmesh_tol=kmesh_tol, bk_complete_tol=bk_complete_tol)
                wannierised = True
            else:
                val = CheckPoint.from_win(win=self.win)
                wannierised = False
        else:
            if not isinstance(val, CheckPoint):
                raise ValueError("val should be a CheckPoint object")
            else:
                wannierised = val.wannierised

        self._files['chk'] = val
        self.wannierised = wannierised
        self.kpt_mp_grid = [tuple(k) for k in
                            np.array(np.round(self.chk.kpt_red * np.array(self.chk.mp_grid)[None, :]),
                                     dtype=int) % self.chk.mp_grid]
        self.win_index = [np.arange(self.chk.num_bands)] * self.chk.num_kpts


    def write(self, seedname, files=None):
        """
        writes the files on disk

        Parameters
        ----------
        seedname : str
            the seedname of the files (including relative/absolute path, but not including the extensions, like `.chk`, `.mmn`, etc)
        files : list(str)
            the list of files extensions to be written. If None, all files are written
        """
        if files is None:
            files = self._files.keys()
        for key in files:
            self.get_file(key).to_w90_file(seedname)


    def get_file(self, key):
        """
        Get the file with the key `key`

        Parameters
        ----------
        key : str
            the key of the file, e.g. 'mmn', 'eig', 'amn', 'uiu', 'uhu', 'siu', 'shu', 'spn'

        Returns
        -------
        `~wannierberri.w90files.W90_file`
            the file with the key `key`
        """
        if key not in self._files:
            raise RuntimeError(f"file '{key}' was not set. Note : implicit set of files is not allowed anymore. Please use set_file() method of the `readfiles` parameter of the constructor")
        return self._files[key]

    def check_conform(self, key, this):
        """
        Check if the file `this` conforms with the other files

        Parameters
        ----------
        key : str
            the key of the file, e.g. 'mmn', 'eig', 'amn', 'uiu', 'uhu', 'siu', 'shu', 'spn'
        this : `~wannierberri.w90files.W90_file`
            the file to be checked

        Raises
        ------
        AssertionError
            if the file `this` does not conform with the other files
        """
        for key2, other in self._files.items():
            for attr in ['NK', 'NB', 'NW', 'NNB']:
                if hasattr(this, attr) and hasattr(other, attr):
                    a = getattr(this, attr)
                    b = getattr(other, attr)
                    if None not in (a, b):
                        assert a == b, f"files {key} and {key2} have different attribute {attr} : {a} and {b} respectively"

    @property
    def win(self):
        """
        Returns the WIN file
        """
        return self.get_file('win')

    @property
    def amn(self):
        """	
        Returns the AMN file
        """
        return self.get_file('amn')

    @property
    def eig(self):
        """
        Returns the EIG file
        """
        return self.get_file('eig')

    @property
    def mmn(self):
        """	
        Returns the MMN file
        """
        return self.get_file('mmn')

    @property
    def uhu(self):
        """	
        Returns the UHU file
        """
        return self.get_file('uhu')

    @property
    def uiu(self):
        """	
        Returns the UIU file
        """
        return self.get_file('uiu')

    @property
    def spn(self):
        """
        Returns the SPN file
        """
        return self.get_file('spn')

    @property
    def siu(self):
        """
        Returns the SIU file
        """
        return self.get_file('siu')

    @property
    def chk(self):
        """
        Returns the checkpoint file
        """
        return self.get_file('chk')

    @property
    def shu(self):
        """
        Returns the SHU file
        """
        return self.get_file('shu')

    @property
    def oam(self):
        """
        Returns the OAM file
        """
        return self.get_file('oam')

    @property
    def unk(self):
        """
        Returns the UNK files
        """
        return self.get_file('unk')

    @property
    def bkvec(self):
        """
        Returns the BKVectors file
        """
        return self.get_file('bkvec')

    @property
    def iter_kpts(self):
        """
        Returns the iterator over the k-points
        """
        return range(self.chk.num_kpts)

    @property
    def wannier_centers_cart(self):
        """
        Returns the Wannier centers stored in the checkpoint file
        """
        return self.chk.wannier_centers_cart

    def check_wannierised(self, msg=""):
        """	
        Check if the system was wannierised

        Parameters
        ----------
        msg : str
            the message to be printed in case of error

        Raises
        ------
        RuntimeError
            if the system was not wannierised
        """
        if not (self.wannierised):
            raise RuntimeError(f"no wannierisation was performed on the WannierData, cannot proceed with {msg}")

    def wannierise(self, **kwargs):
        """
        Perform the wannierisation procedure calling `~wannierberri.wannierise.wannierise`

        Parameters
        ----------
        kwargs : dict
            the keyword arguments to be passed to `~wannierberri.wannierise.wannierise`
        """
        from .. import wannierise
        wannierise(self,
                   irreducible=self.irreducible,
                   **kwargs)

    def write_epw(self, path=None, alat_angstrom=None, seedname_pw=None,
                  exclude_bands=None, nbndskip_occ=None,
                  ukk_name="Ukk.dat", mmn_name="mmn.dat", bkvec_name="bkvec.dat", eig_name="eig.dat"
                  ):
        """
        Write the files needed for EPW

        Parameters
        ----------
        path : str
            the path where to write the files. If None, the current working directory is used
        alat_angstrom : float
            the lattice parameter in Angstrom. If None, it is read from the seedname_pw.save/data-file-schema.xml file.
        seedname_pw : str
            the seedname of the pwscf calculation. If None, it is assumed to be the same as the seedname of the WannierData
        exclude_bands : list of int
            the list of bands to be excluded from the EPW calculation. or a string like "1-3,5,7-9" to exclude bands 1,2,3,5,7,8,9. If None, it is read from the win file.
            Note: if string - the bands are 1-indexed, and the ranges are inclusive. If list of int - the bands are 0-indexed.
        nbndskip_occ : int
            the number of occupied bands skipped. If None, it will be determined from exclude_bands as the first contiguous block of excluded bands starting from the lowest band. 
        ukk_name, mmn_name, bkvec_name, eig_name : str
            the names of the files to be written (in the path directory)
        """

        if eig_name is None:
            eig_name = f"{self.seedname}.eig"
        if path is None:
            path = os.getcwd()
        # create the folder if it does not exist
        os.makedirs(path, exist_ok=True)

        if alat_angstrom is None:
            from ..utility import get_alat_espresso
            if seedname_pw is None:
                seedname_pw = self.seedname
            alat_angstrom = get_alat_espresso(seedname_pw)


        if exclude_bands is None:
            try:
                exclude_bands = self.win["exclude_bands"]
            except KeyError as e:
                raise ValueError(f"exclude_bands is not set in the win file, and was not provided as an argument. Please provide it as an argument to write_epw() :{e}")
        elif isinstance(exclude_bands, str):
            exclude_bands = WIN.parse_exclude_bands(exclude_bands)

        self.chk.write_epw(os.path.join(path, ukk_name), alat_angstrom, exclude_bands, nbndskip_occ)
        self.bkvec.write_epw(os.path.join(path, bkvec_name))
        self.mmn.write_epw(os.path.join(path, mmn_name))
        eig_path = os.path.join(path, eig_name)
        if not os.path.exists(eig_path):
            self.eig.to_w90_file(eig_path, ignore_extension=True)


    def apply_window(self, *args, **kwargs):
        raise NotImplementedError("apply_window is deprecated. Use select_bands instead")

    def select_bands(self,
                     win_min=-np.inf, win_max=np.inf,
                     band_start=None, band_end=None,
                     selected_bands=None,
                     allow_again=False,
                     verbose=False):
        """
        exclude some bands from the data  
        NNote: use with caution, if you add files afterwards. If it is just to modify the outer 
        window, now you can use `wannierise(... outer_min=.., outer_max=...)` without modifying the data, and it will be applied to the data when needed. But if you want to modify the inner window, you need to use this function, and then it is your responsibility to check that the modified data is consistent with the window.

        Parameters
        ----------
        win_min, win_max : float
            the minimum and maximum energy of the window. Only the bands that are ENTIRELY below win_min or ENTIRELY above win_max are EXCLUDED
        band_start, band_end : int
            the range of bands to be included (the numeration in the current system, not in the original (if bands are selected more than once))
            note : the pythonic indexing is used, so the included bands are [band_start, band_start+1, ... band_end-1]
        selected_bands : array((NB,), dtype=bool) or list of int
            if present, the those bands are selected, and the other parameters are ignored
        allow_again : bool
            if False, but bands were already selected, raise an error. 

        Returns
        -------
        new_selected_bands : list of int
            the indices of bands that were actually selected. If data files are added to the dataset later, one should manually select those bands 
            before adding, using the `select_bands` method of those objects
        """
        if self.bands_were_selected and not allow_again:
            raise RuntimeError("bands were already selected, cannot select them again. To allow it, set allow_again=True (on your own risk)")
        if selected_bands is not None:
            if isinstance(selected_bands, list):
                selected_bands = np.array(selected_bands)
            if selected_bands.dtype == np.bool:
                selected_bands = np.where(selected_bands)[0]
                assert selected_bands.shape == (self.eig.NB,), f"selected bands should be of shape (NB,), not {selected_bands.shape}"
            else:
                assert np.issubdtype(selected_bands.dtype, np.integer), f"selected_bands should be a list of int or a boolean array, not {selected_bands.dtype}"
                assert np.all(selected_bands >= 0), f"selected bands should be non-negative, not {selected_bands}"
                assert np.all(selected_bands < self.eig.NB), f"selected bands should be less than {self.eig.NB}, not {selected_bands}"
        else:
            selected_bands_bool = np.ones((self.eig.NB), dtype=bool)
            if band_end is not None:
                selected_bands_bool[band_end:] = False
            if band_start is not None:
                selected_bands_bool[:band_start] = False
            if win_min > -np.inf or win_max < np.inf:
                assert self.has_file('eig'), "eig file is not set - needed to apply window"
                select_energy = [(E < win_max) * (E > win_min) for E in self.eig.data.values()]
                select_energy = np.any(select_energy, axis=0)
                selected_bands_bool = selected_bands_bool * select_energy
            selected_bands = np.where(selected_bands_bool)[0]

        logger.info(f"selected_bands = {selected_bands}")
        if verbose:
            logger.info("before selecting bands")
            for key, val in self._files.items():
                if key != 'win' and key != 'chk':
                    logger.info(f"key = {key} ,number of bands = {val.NB}")
                if key == 'chk':
                    logger.info(f"key = {key} ,number of bands = {val.num_bands}")
        for key in FILES_CLASSES:
            if key in self._files:
                if key == 'win':
                    win = self._files['win']
                    win['dis_win_min'] = win_min
                    win['dis_win_max'] = win_max
                else:
                    # logger.info(f"applying window to {key} {val}")
                    self.get_file(key).select_bands(selected_bands)
        if self.has_file('symmetrizer'):
            self.symmetrizer.select_bands(selected_bands)
        if verbose:
            logger.info("after selecting bands")
            for key, val in self._files.items():
                if key != 'win' and key != 'chk':
                    logger.info(f"key = {key} ,number of bands = {val.NB}")
                    if hasattr(val, 'data') and key != 'unk':
                        logger.info(f"key = {key} ,shape of data= {[d.shape for d in val.data.values()]}")
                if key == 'chk':
                    logger.info(f"key = {key} ,number of bands = {val.num_bands}")
        self.bands_were_selected = True
        self.selected_bands = selected_bands
        return selected_bands


    def check_symmetry(self, silent=False):
        """
        Check the symmetry of the system
        """

        err_eig = self.symmetrizer.check_eig(self.eig)
        err_amn = self.symmetrizer.check_amn(self.amn)
        if not silent:
            logger.info(f"eig symmetry error : {err_eig}")
            logger.info(f"amn symmetry error : {err_amn}")
        return err_eig, err_amn

    def set_random_symmetric_projections(self):
        """
        Set random symmetric projections for the system,
        according to the symmetrizer object
        """
        self.set_file("amn", self.symmetrizer.get_random_amn(), overwrite=True)



    def calc_WF_real_space(self,
                           sc_min=-1, sc_max=1,
                           select_WF=None,
                           reduce_r_points=1,
                           make_close_to_real_real=True):
        """
        calculate Wannier functions on a real-space grid

        Parameters
        ----------
        sc_min, sc_max : int or array-like
            the minimum and maximum supercell indices in the real space (sc_min is typically negative)
            if sc_max+1-sc_min exceeds the mp_grid, the grid is truncated
        select_WF : list(int)
            the list of Wannier functions to be calculated
        reduce_r_points : int or array-like
            the factor by which the grid is reduced in each direction (the grid shopuld be divisible by this factor)
        make_close_to_real_real : bool
            if True, apply to each Wannier function a phase such that the value at the maximum density is real

        Returns
        -------
        sc_origin : array((3,))
            the origin of the supercell in the real space
        sc_basis : array((3,3))
            the basis of the supercell in the real space
        WF : array((nWF, nr0, nr1, nr2, nspinor))
            the Wannier functions on the real space grid
        rho : array((nWF,nr0, nr1, nr2))
            the density of the Wannier functions on the real space grid (rho = |WF|^2fl)

        Note
        ----

        the norm is such that sum_r |WF|^2 = 1
        """
        self.check_wannierised("cannot calculate Wannier functions in the real space ")
        assert self.has_file("unk"), "UNK files are not set"

        def to_3array(x: int):
            if isinstance(x, int):
                return np.array([x] * 3)
            else:
                return np.array(x)

        sc_min_vec = to_3array(sc_min)
        sc_max_vec = to_3array(sc_max + 1)
        mp_grid = np.array(self.chk.mp_grid)
        sc_min_vec = np.maximum(sc_min_vec, -mp_grid // 2)
        sc_max_vec = np.minimum(sc_max_vec, (mp_grid + 1) // 2)
        sc_size_vec = sc_max_vec - sc_min_vec

        reduce_r_points = to_3array(reduce_r_points)
        logger.info(f"self.unk.grid_size={self.unk.grid_size}")
        logger.info(f"reduc_r_points = {reduce_r_points}")
        real_grid = np.array(self.unk.grid_size)
        assert np.all(real_grid % reduce_r_points == 0), f"cannot reduce grid {real_grid} by factors {reduce_r_points} - not divisible"
        real_grid = real_grid // reduce_r_points
        nr0, nr1, nr2 = real_grid

        nr_tot = nr0 * nr1 * nr2

        if select_WF is None:
            select_WF = range(self.chk.num_wann)

        mp_grid = np.array(self.chk.mp_grid)

        kpoints_red = self.chk.kpt_red
        kpoints_grid = self.chk.kpt_grid

        exp_one = np.exp(2j * np.pi / (mp_grid * real_grid))

        exp_grid = [exp_one[i] ** np.arange(real_grid[i]) for i in range(3)]  # phases at x_j = j / n, j = 0 … n-1

        output_grid_size = real_grid * sc_size_vec

        nspinor = 2 if self.unk.spinor else 1
        real_lattice = self.chk.real_lattice

        WF = np.zeros(tuple(output_grid_size) + (nspinor, len(select_WF),), dtype=complex)
        sc_origin = sc_min_vec @ real_lattice
        sc_basis = sc_size_vec[:, None] * real_lattice

        for ik in range(self.chk.num_kpts):
            assert ik in self.unk.data, "plotWF from irreducible kpoints is not implemented yet"
            U = self.unk.data[ik].copy()
            U = U[:, ::reduce_r_points[0], ::reduce_r_points[1], ::reduce_r_points[2], :]
            U = cached_einsum("m...,mn->...n", U, self.chk.v_matrix[ik][:, select_WF])
            k_int = kpoints_grid[ik]
            k_latt = kpoints_red[ik]
            exp_loc = [exp_grid[i]**k_int[i] for i in range(3)]
            U[:] *= exp_loc[0][:, None, None, None, None]
            U[:] *= exp_loc[1][None, :, None, None, None]
            U[:] *= exp_loc[2][None, None, :, None, None]
            for i0 in range(sc_size_vec[0]):
                for i1 in range(sc_size_vec[1]):
                    for i2 in range(sc_size_vec[2]):
                        iR = np.array([i0, i1, i2]) + sc_min_vec
                        phase = np.exp(2j * np.pi * np.dot(iR, k_latt))
                        WF[i0 * nr0:(i0 + 1) * nr0, i1 * nr1:(i1 + 1) * nr1, i2 * nr2:(i2 + 1) * nr2, :, :] += U * phase

        WF = WF.transpose((4, 0, 1, 2, 3)) / np.prod(mp_grid) / np.sqrt(nr_tot)

        if make_close_to_real_real and not self.unk.spinor:
            for i in range(WF.shape[0]):
                data = WF[i].copy()
                shape = data.shape
                data = data.reshape(-1)
                pos = np.argmax(abs(data))
                w = data[pos]
                data *= w.conj() / abs(w)
                imag_max = abs(data.imag).max()
                logger.info(f"wannier function {select_WF[i]} : Im/Re ratio {imag_max / abs(w)} ({data[pos]})")
                WF[i] = data.reshape(shape)

        rho = np.sum((WF * WF.conj()).real, axis=4)

        return sc_origin, sc_basis, WF, rho

    def get_xsf(self, sc_origin=None, sc_basis=None, data=None, atoms_cart=None, atoms_names=None, conv_cell=None, ):
        """
        get the string for XSF file from the data

        sc_origin, sc_basis 
            see calc_WF_real_space()
        data : array((nr0, nr1, nr2))
            the data to be plotted (only one spinor component is acepted)
        atoms_cart : array((natoms, 3))
            the atomic positions in cartesian coordinates (if None, the atomic positions are taken from the WIN file)
        atoms_names : list(str)
            the atomic names (if None, the atomic names are taken from the WIN file)
        conv_cell : array((3,3))
            the conventional cell (if None, the conventional cell is not written)

        Returns
        -------
        str
            the string for the XSF file


        """
        A = self.chk.real_lattice
        if atoms_cart is None:
            if hasattr(self, "atomic_positions_frac"):
                atoms_cart = self.atomic_positions_frac @ A
            elif hasattr(self, "atomic_positions_cart"):
                atoms_cart = self.atomic_positions_cart
            elif "atoms_cart" in self.win:
                atoms_cart = self.win["atoms_cart"]
            elif "atoms_frac" in self.win:
                atoms_cart = self.win["atoms_frac"] @ A
            else:
                atoms_cart = []
        if atoms_names is None:
            if hasattr(self, "atomic_names"):
                atoms_names = self.atomic_names
            elif "atoms_names" in self.win:
                atoms_names = self.win["atoms_names"]
            else:
                atoms_names = ["X"] * len(atoms_cart)

        out = f"""  #
        # Produced by WannierBerri https://wannier-berri.org
        # On {datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
        #
CRYSTAL
PRIMVEC
{A[0, 0]: 20.10f} {A[0, 1]: 20.10f} {A[0, 2]: 20.10f}
{A[1, 0]: 20.10f} {A[1, 1]: 20.10f} {A[1, 2]: 20.10f}
{A[2, 0]: 20.10f} {A[2, 1]: 20.10f} {A[2, 2]: 20.10f}
"""
        if conv_cell is not None:
            out += f"""CONVVEC
{conv_cell[0, 0]: 20.10f} {conv_cell[0, 1]: 20.10f} {conv_cell[0, 2]: 20.10f}
{conv_cell[1, 0]: 20.10f} {conv_cell[1, 1]: 20.10f} {conv_cell[1, 2]: 20.10f}
{conv_cell[2, 0]: 20.10f} {conv_cell[2, 1]: 20.10f} {conv_cell[2, 2]: 20.10f}
        """
        out += f"""PRIMCOORD
{len(atoms_cart)} 1
"""
        for a, c in zip(atoms_names, atoms_cart):
            out += f"{a} {c[0]: 20.10f} {c[1]: 20.10f} {c[2]: 20.10f}\n"
        out += "\n\n\n"

        # in order to get the "non-periodic" grid for xcrysden
        shape = np.array(data.shape[:3])
        sc_basis_loc = sc_basis * ((shape - 1) / shape)[:, None]

        def get_data_block(ind, dat):
            out_loc = f"""BEGIN_DATAGRID_3D_wannier_function_{ind}
{dat.shape[0]} {dat.shape[1]} {dat.shape[2]}
{sc_origin[0]: 20.10f} {sc_origin[1]: 20.10f} {sc_origin[2]: 20.10f}
{sc_basis_loc[0, 0]: 20.10f} {sc_basis_loc[0, 1]: 20.10f} {sc_basis_loc[0, 2]: 20.10f}
{sc_basis_loc[1, 0]: 20.10f} {sc_basis_loc[1, 1]: 20.10f} {sc_basis_loc[1, 2]: 20.10f}
{sc_basis_loc[2, 0]: 20.10f} {sc_basis_loc[2, 1]: 20.10f} {sc_basis_loc[2, 2]: 20.10f}
"""
            dat = dat.reshape(-1, order='F')
            num_per_string = 6
            for i in range(0, len(dat), num_per_string):
                out_loc += " ".join(f"{x: 20.10f}" for x in dat[i:i + num_per_string]) + "\n"
            out_loc += f"END_DATAGRID_3D_wannier_function_{ind}\n"
            return out_loc


        if data is not None:
            out += "BEGIN_BLOCK_DATAGRID_3D\nwannier_functions\n"
            if data.ndim == 3:
                data = data[None, ...]
            for i, dat in enumerate(data):
                out += get_data_block(i, dat)
            out += "END_BLOCK_DATAGRID_3D\n"

        return out

    def plotWF(self,
               sc_min=-1, sc_max=1,
               select_WF=None,
               reduce_r_points=1,
               make_real=True,
               atoms_cart=None, atoms_names=None,
               path=None
               ):
        """
        plot the Wannier functions on the real space grid and save them in the XSF format
        the output files are named as `path` + `index`.xsf

        Parameters
        ----------
        sc_min, sc_max : int or array-like
            the minimum and maximum supercell indices in the real space (sc_min is typically negative)
            if sc_max+1-sc_min exceeds the mp_grid, the grid is truncated
        select_WF : list(int)
            the list of Wannier functions to be calculated
        reduce_r_points : int or array-like
            the factor by which the grid is reduced in each direction (the grid shopuld be divisible by this factor)
        make_real : bool
            if True, apply to each Wannier function a phase such that the value at the maximum density is real
        atoms_cart : array((natoms, 3))
            the atomic positions in cartesian coordinates (if None, the atomic positions are taken from the WIN file)
        atoms_names : list(str)
            the atomic names (if None, the atomic names are taken from the WIN file)
        path : str
            the path to save the files (the files are named as `path` + `index`.xsf)
            if None, the files are saved as `seedname`.WF`index`.xsf

        Returns
        -------
        sc_origin : array((3,))
            the origin of the supercell in the real space
        sc_basis : array((3,3))
            the basis of the supercell in the real space
        WF : array((nWF, nr0, nr1, nr2, nspinor))
            the Wannier functions on the real space grid
        rho : array((nWF,nr0, nr1, nr2))
            the density of the Wannier functions on the real space grid (rho = |WF|^2)
        """
        if path is None:
            path = f"{self.seedname}.WF"
        if select_WF is None:
            select_WF = range(self.chk.num_wann)

        sc_origin, sc_basis, WF, rho = self.calc_WF_real_space(sc_min=sc_min, sc_max=sc_max,
                                                               select_WF=select_WF,
                                                               reduce_r_points=reduce_r_points,
                                                               make_close_to_real_real=make_real)
        assert not self.unk.spinor, "plotting Wannier functions is not implemented for spinors"
        WF = WF[..., 0]  # take the only spinor component
        for i, j in enumerate(select_WF):
            filename = path + f"{j:04d}.xsf"
            xsf_str = self.get_xsf(sc_origin=sc_origin, sc_basis=sc_basis,
                                   atoms_cart=atoms_cart, atoms_names=atoms_names,
                                   data=WF[i].real)
            with open(filename, "w") as f:
                f.write(xsf_str)

        return sc_origin, sc_basis, WF, rho
