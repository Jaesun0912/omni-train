import os
import os.path as osp
import time
import warnings
from collections import Counter
from typing import Any, Callable, Dict, List, Optional, Union

import numpy as np
import torch.distributed as dist
from ase.data import chemical_symbols
from fairchem.core.datasets import AseDBDataset
from tqdm import tqdm

import sevenn._keys as KEY
import sevenn.util as util
from sevenn._const import NUM_UNIV_ELEMENT
from sevenn.atom_graph_data import AtomGraphData
from sevenn.train.atoms_dataset import SevenNetAtomsDataset
from sevenn.train.dataload import _set_atoms_y


class SevenNetASElmdbDataset(SevenNetAtomsDataset):
    def __init__(
        self,
        cutoff: float,
        files: Union[str, List[str]],
        #sequence: Optional[List[int]] = None,
        stat_sequence_info: Union[str, float, int] = 10000,
        is_auto_mode: bool = False,
        data_weight: Optional[Union[float, Dict[str, float]]] = None,
        atoms_filter: Optional[Callable] = None,  # not used yet
        atoms_transform: Optional[Callable] = None,
        graph_transform: Optional[Callable] = None,
        **process_kwargs,
    ):
        self.cutoff = cutoff
        if isinstance(files, str):
            files = [files]  # user convenience
        files = [osp.abspath(file) for file in files]

        self._files = files
        self.is_auto_mode = is_auto_mode
        self.atoms_filter = atoms_filter
        self.atoms_trasform = atoms_transform
        self.graph_trasform = graph_transform
        self._scanned = False
        self._avg_num_neigh_approx = None
        self.statistics = {}

        self._dataset = AseDBDataset(config=dict(src=files))
        """
        if sequence:
            self.total_sequence = np.array(sequence)
        else:
            _seq = list(range(len(self._dataset)))
            np.random.shuffle(_seq)
            self.total_sequence = _seq
        """

        if isinstance(stat_sequence_info, str) and osp.exists(stat_sequence_info):
            self.stat_sequence = np.load(stat_sequence_info)
        elif isinstance(stat_sequence_info, int):
            #sample_num = min(len(self.total_sequence), stat_sequence_info)
            sample_num = min(len(self), stat_sequence_info)
            """
            self.stat_sequence = np.random.choice(
                self.total_sequence, sample_num, replace=False
            )
            """
            self.stat_sequence = np.random.choice(
                np.arange(len(self)), sample_num, replace=False
            )
        elif isinstance(stat_sequence_info, float):
            #sample_num = int(len(self.total_sequence) * stat_sequence_info)
            sample_num = int(len(self) * stat_sequence_info)
            """
            self.stat_sequence = np.random.choice(
                self.total_sequence, sample_num, replace=False
            )
            """
            self.stat_sequence = np.random.choice(
                np.arange(len(self)), sample_num, replace=False
            )
        else:
            raise ValueError(
                'stat_sequence_info should be one of str, int, float, '
                + f'but got {type(stat_sequence_info)}'
            )
        #self._run_sequence = self.total_sequence

        if data_weight is None:  # not used
            self.use_data_weight = False
        elif isinstance(data_weight, float):
            self.use_data_weight = True
            self.data_weight = {
                'energy': data_weight,
                'force': data_weight,
                'stress': data_weight,
            }
        else:  # given as dictionary
            self.use_data_weight = True
            self.data_weight = {'energy': 1., 'force': 1., 'stress': 1.}
            self.data_weight.update(data_weight)


    def __len__(self):
        # total, run_sequence deprecated.
        # Should only be used in OrderedSampler.__init__
        #return len(self._run_sequence)
        return len(self._dataset)

    def __getitem__(self, index):
        #idx = self._run_sequence[index]
        #atoms = self.set_atoms_y_with_idx(idx)
        atoms = self.set_atoms_y_with_idx(index)
        if self.atoms_trasform is not None:
            atoms = self.atoms_trasform(atoms)

        graph = self._graph_build(atoms)
        if self.graph_trasform is not None:
            graph = self.graph_trasform(graph)

        if self.use_data_weight:
            graph[KEY.DATA_WEIGHT] = self.data_weight

        return AtomGraphData.from_numpy_dict(graph)

    def preload(self):
        print('Start preload..., fulfilling OS cache')
        print('Quick if it was already loaded into cache. Check "free -h"')
        print('May useless if the RAM is smaller than dataset size')
        print(f'Number of files: {len(self._dataset.dbs)}', flush=True)
        end = time.time()
        for lmdbdb in tqdm(self._dataset.dbs):
            lmdb_env = lmdbdb.env
            with lmdb_env.begin(write=False) as txn:
                with txn.cursor() as cursor:
                    if cursor.first():  # move cursor to start, skip 0 len db
                        while cursor.next():
                            _, _ = cursor.key(), cursor.value()
                            # dct = orjson.loads(zlib.decompress(v))
        print(f'Preload elapsed (sec): {time.time() - end:.4f}', flush=True)

    def set_atoms_y_with_idx(self, idx):
        atoms = self._dataset.get_atoms(idx)
        atoms = _set_atoms_y([atoms])[0]
        return atoms

    """
    def continue_from_data_progress(
        self,
        total_data_num: int = -1,
        current_data_index: int = 0,
        sequence: Optional[List[int]] = None,
    ):
        if total_data_num < 0:  # Nothing to continue
            return
        elif total_data_num != len(self._dataset):
            raise ValueError(
                'data_progress is not compatible with the dataset'
                + 'set reset_data_progress: True to fresh start'
            )
        if sequence is not None:
            assert len(sequence) == len(self._dataset)
            self.total_sequence = sequence
        self._truncated_sequence(current_data_index)

    def set_epoch(self, epoch: int, is_ddp: bool):
        '''
        Should be called before every epoch
        Mimic behavior of distributed sampler
        '''
        # TODO: rngkey things based on epoch?
        self.shuffle_sequence(is_ddp)
        self._run_sequence = self.total_sequence

    def _truncated_sequence(self, index):
        '''
        Used to start from middle of index (for continuing large-data training)
        Also changes __len__ of the dataset
        '''
        self._run_sequence = self.total_sequence[index:]

    def shuffle_sequence(self, broadcast=False):
        # ambiguous as both run_sequence and total_sequece can be random idx
        # assume total_sequnce is the one that is shuffled every epoch and
        # run_sequence is simlpy for truncation of total_sequence for continue
        shuffled = np.random.permutation(self.total_sequence)
        if broadcast:
            shuffled_bcast = [shuffled]
            dist.broadcast_object_list(shuffled_bcast, src=0)
            shuffled = shuffled_bcast[0]
        self.total_sequence = shuffled

    def save_sequence(self, filename):  # should not used
        np.save(filename, self.total_sequence)
    """
    @property
    def species(self):
        mode = (
            'total' if self.is_auto_mode else 'stat'
        )  # species should be fully scanned only in `auto` mode
        self.run_stat(mode=mode)
        return [z for z in self.statistics['_natoms'].keys() if z != 'total']

    @property
    def avg_num_neigh(self, n_sample=10000):
        if self._avg_num_neigh_approx is None:
            if len(self.stat_sequence) > n_sample:
                warnings.warn(
                    """SevenNetASElmdbDataset does not provide correct avg_num_neigh
                    as it does not build graph. We will compute only random 10000
                    structures graph to approximate this value. If you want more
                    precise avg_num_neigh, use SevenNetGraphDataset. If it is not
                    viable due to memory limit, you need online algorithm to do this
                    , which is not yet implemented in the SevenNet"""
                )
            n_sample = min(len(self.stat_sequence), n_sample)
            indices = np.random.choice(self.stat_sequence, n_sample, replace=False)
            n_neigh = []
            for i in indices:
                atoms = self.set_atoms_y_with_idx(i)
                graph = self._graph_build(atoms)
                _, nn = np.unique(graph[KEY.EDGE_IDX][0], return_counts=True)
                n_neigh.append(nn)
            n_neigh = np.concatenate(n_neigh)
            self._avg_num_neigh_approx = np.mean(n_neigh)
        return self._avg_num_neigh_approx

    def run_stat(self, mode='stat'):
        """
        Loop over dataset and init any statistics might need
        Unlink SevenNetGraphDataset, neighbors count is not computed as
        it requires to build graph
        """
        if self._scanned is True:
            return  # statistics already computed
        target_sequence = (
            #self.stat_sequence if mode == 'stat' else self.total_sequence
            self.stat_sequence if mode == 'stat' else np.arange(len(self))
        )
        y_keys: List[str] = [KEY.ENERGY, KEY.PER_ATOM_ENERGY, KEY.FORCE, KEY.STRESS]
        natoms_counter = Counter()
        composition = np.zeros((len(target_sequence), NUM_UNIV_ELEMENT))
        stats: Dict[str, Dict[str, Any]] = {y: {'_array': []} for y in y_keys}

        for i, atom_idx in enumerate(
            tqdm(target_sequence, desc='run_stat', total=len(target_sequence))
        ):
            atoms = self._dataset.get_atoms(atom_idx)
            atoms = _set_atoms_y([atoms])[0]
            z = atoms.get_atomic_numbers()
            natoms_counter.update(z.tolist())
            composition[i] = np.bincount(z, minlength=NUM_UNIV_ELEMENT)
            for y, dct in stats.items():
                if y == KEY.ENERGY:
                    dct['_array'].append(atoms.info['y_energy'])
                elif y == KEY.PER_ATOM_ENERGY:
                    dct['_array'].append(atoms.info['y_energy'] / len(atoms))
                elif y == KEY.FORCE:
                    dct['_array'].append(atoms.arrays['y_force'].reshape(-1))
                elif y == KEY.STRESS:
                    dct['_array'].append(atoms.info['y_stress'].reshape(-1))

        for y, dct in stats.items():
            if y == KEY.FORCE:
                array = np.concatenate(dct['_array'])
            else:
                array = np.array(dct['_array']).reshape(-1)
            dct.update(
                {
                    'mean': float(np.mean(array)),
                    'std': float(np.std(array)),
                    'median': float(np.quantile(array, q=0.5)),
                    'max': float(np.max(array)),
                    'min': float(np.min(array)),
                    '_array': array,
                }
            )

        natoms = {chemical_symbols[int(z)]: cnt for z, cnt in natoms_counter.items()}
        natoms['total'] = sum(list(natoms.values()))
        self.statistics.update(
            {
                '_composition': composition,
                '_natoms': natoms,
                **stats,
            }
        )
        self._scanned = True


def _get_keys_from_config(config, start, end):
    keys = []
    for k in config:
        if k.startswith(start) and k.endswith(end):
            keys.append(k)
    return keys


def from_config(
    config: dict[str, Any],
    working_dir: str = os.getcwd(),
    dataset_keys: Optional[list[str]] = None,
    sequence_keys: Optional[list[str]] = None,
):
    from sevenn.sevenn_logger import Logger

    log = Logger()
    if dataset_keys is None:
        dataset_keys = _get_keys_from_config(config, 'load_', '_path')

    if sequence_keys is None:
        sequence_keys = _get_keys_from_config(config, 'load_', '_sequence')

    if KEY.LOAD_TRAINSET not in dataset_keys:
        raise ValueError(f'{KEY.LOAD_TRAINSET} must be present in config')

    # initialize arguments for loading dataset
    dataset_args = {
        'cutoff': config[KEY.CUTOFF],
        **config[KEY.DATA_FORMAT_ARGS],
    }

    chem_keys = [KEY.CHEMICAL_SPECIES, KEY.NUM_SPECIES, KEY.TYPE_MAP]
    is_auto_mode = all([config[ck] == 'auto' for ck in chem_keys])

    datasets: Dict[str, SevenNetASElmdbDataset] = {}
    for dk in dataset_keys:
        if not (paths := config[dk]):
            continue
        if isinstance(paths, str):
            paths = [paths]
        name = dk.split('_')[1].strip()
        sk = dk.replace('_path', '_sequence')

        total_sequence_path = None
        stat_sequence_info = 10000
        if sk in config:
            #total_sequence_path = config[sk].get('total_sequence_path', None)
            stat_sequence_info = config[sk].get('stat_sequence_info', None)
        dataset_args.update(
            {
                'files': paths,
                #'sequence_file': total_sequence_path,
                'stat_sequence_info': stat_sequence_info,
                'is_auto_mode': is_auto_mode,
            }
        )
        datasets[name] = SevenNetASElmdbDataset(**dataset_args)

    if not config[KEY.COMPUTE_STATISTICS]:
        log.writeline(
            """
            Computing statistics is skipped, note that if any of other
            configurations requires statistics (shift, scale, avg_num_neigh,
            chemical_species as auto), SevenNet eventually raise an error!
            """
        )
        return datasets

    train_set = datasets['trainset']
    chem_species = set(train_set.species)

    # print statistics of each dataset
    for name, dataset in datasets.items():
        dataset.run_stat()
        log.bar()
        log.writeline(f'{name} distribution (may subsampled):')
        log.statistic_write(dataset.statistics)
        log.format_k_v('# atoms (node)', dataset.natoms, write=True)
        # log.format_k_v('# structures (graph)', len(dataset), write=True)
        log.format_k_v('# total structures in db', len(dataset._dataset), write=True)

        chem_species.update(dataset.species)
    log.bar()

    # initialize known species from dataset if 'auto'
    # sorted to alphabetical order (which is same as before)
    if is_auto_mode:  # see parse_input.py
        log.writeline('Known species are obtained from the dataset')
        config.update(util.chemical_species_preprocess(sorted(list(chem_species))))

    # retrieve shift, scale, conv_denominaotrs from user input (keyword)
    init_from_stats = [KEY.SHIFT, KEY.SCALE, KEY.CONV_DENOMINATOR]
    for k in init_from_stats:
        input = config[k]  # statistic key or numbers
        # If it is not 'str', 1: It is 'continue' training
        #                     2: User manually inserted numbers
        if isinstance(input, str) and hasattr(train_set, input):
            var = getattr(train_set, input)
            config.update({k: var})
            log.writeline(f'{k} is obtained from statistics')
        elif isinstance(input, str) and not hasattr(train_set, input):
            raise NotImplementedError(input)

    return datasets
