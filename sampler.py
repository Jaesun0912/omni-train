import math
import numpy as np
from typing import Iterator, List, Optional

import torch
import torch.utils.data.sampler

from torch_geometric.data import Dataset


class DynamicBatchSampler(torch.utils.data.sampler.Sampler):
    r"""Extension of torch_geometric.loader.dynamic_batch_sampler that
    can apply sampling condition for nodes, edges, batch_size simultaneously

    Args:
        dataset (Dataset): Dataset to sample from.
        max_num_nodes (int, optional): Size of mini-batch to aim for in number of
            nodes
        max_num_edges (int, optional): Size of mini-batch to aim for in number of
            edges
        max_num_graphs (int, optional): Size of mini-batch to aim for in number of
            graphs
        shuffle (bool, optional): If set to :obj:`True`, will have the data
            reshuffled at every epoch. (default: :obj:`False`)
        skip_too_big (bool, optional): If set to :obj:`True`, skip samples
            which cannot fit in a batch by itself. (default: :obj:`False`)
        num_steps (int, optional): The number of mini-batches to draw for a
            single epoch. If set to :obj:`None`, will iterate through all the
            underlying examples, but :meth:`__len__` will be :obj:`None` since
            it is ambiguous. (default: :obj:`None`)
    """

    def __init__(
        self,
        dataset: Dataset,
        max_num_nodes: Optional[int] = None,
        max_num_edges: Optional[int] = None,
        max_num_graphs: Optional[int] = None,
        shuffle: bool = False,
        skip_too_big: bool = False,
        num_steps: Optional[int] = None,
    ):
        self.dataset = dataset
        self.max_num_nodes = max_num_nodes or float('inf')
        self.max_num_edges = max_num_edges or float('inf')
        self.max_num_graphs = max_num_graphs or float('inf')
        self.shuffle = shuffle
        self.skip_too_big = skip_too_big
        self.num_steps = num_steps
        self.max_steps = num_steps or len(dataset)

    def __iter__(self) -> Iterator[List[int]]:
        if self.shuffle:
            indices = torch.randperm(len(self.dataset)).tolist()
        else:
            indices = range(len(self.dataset))

        samples: List[int] = []
        current_num_nodes: int = 0
        current_num_edges: int = 0
        num_steps: int = 0
        num_processed: int = 0

        while num_processed < len(self.dataset) and num_steps < self.max_steps:
            for i in indices[num_processed:]:
                data = self.dataset[i]
                num_nodes: int = data.num_nodes  # type: ignore
                num_edges: int = data.num_edges  # type: ignore

                if (
                    current_num_nodes + num_nodes > self.max_num_nodes
                    or current_num_edges + num_edges > self.max_num_edges
                    or len(samples) == self.max_num_graphs
                ):
                    if len(samples) == 0:
                        if self.skip_too_big:
                            num_processed += 1  # todo add logging for this
                            continue
                    else:  # Mini-batch filled:
                        break

                samples.append(i)
                num_processed += 1
                current_num_nodes += num_nodes
                current_num_edges += num_edges
            yield samples
            samples: List[int] = []
            current_num_nodes = 0
            current_num_edges = 0
            num_steps += 1

    def __len__(self) -> int:
        if self.num_steps is None:
            raise ValueError(
                f"The length of '{self.__class__.__name__}' is "
                f'undefined since the number of steps per epoch '
                f'is ambiguous. Either specify `num_steps` or '
                f'use a static batch sampler.'
            )

        return self.num_steps


class OrderedSampler(torch.utils.data.sampler.Sampler):
    def __init__(
        self,
        dataset,
        sequence: Optional[List[int]] = None,
        shuffle: bool = False,
        seed: int = 777,
        world_size: int = 1,
        rank: int = 0,
    ):
        """
        Work both for single / multi GPU
        For single, use world_size=1, rank=0 (default)
        """
        #self.dataset = dataset
        if sequence is None:
            self.sequence = np.arange(len(dataset))
        else:
            self.sequence = np.array(sequence)
        #self._run_sequence = total_sequence
        self.shuffle = shuffle
        self.rng = np.random.default_rng(seed)

        assert world_size > 0 and rank < world_size
        self.world_size = world_size
        self.rank = rank
        
        self.total_samples_per_rank =\
            math.ceil(len(self.sequence) / self.world_size)
        self.total_size = self.total_samples_per_rank * self.world_size

        self._start_index = 0


    def continue_from_data_progress(
        self,
        numpy_rng_state: dict,
        total_data_num: int = -1,
        current_data_index: int = 0,
        # sequence: Optional[List[int]] = None,
    ):
        if numpy_rng_state is not None:
            self.rng.bit_generator.state = numpy_rng_state
        if total_data_num < 0:  # Nothing to continue
            return
        elif total_data_num != len(self.sequence):
            raise ValueError(
                'data_progress not compatible'
                + 'set reset_data_progress: True'
            )
        self._start_index = current_data_index


    def get_rng_state(self):
        return self.rng.bit_generator.state


    def permutate_sequence(self):
        return self.rng.permutation(self.sequence)


    def refresh_sequence(self):
        self._start_index = 0
        

    def __iter__(self) -> Iterator[int]:
        indices = self.sequence.copy()
        if self.shuffle:
            # deterministically shuffle based on numpy rng state
            indices = self.permutate_sequence()

        # add extra samples to make it evenly divisible
        padding_size = self.total_size - len(indices)
        if padding_size <= len(indices):
            padding_sequence = indices[:padding_size]
        else:
            rep_num = math.ceil(padding_size / len(indices))
            padding_sequence = np.tile(indices, rep_num)[:padding_size]
        indices = np.concatenate((indices, padding_sequence))
        assert len(indices) == self.total_size

        # subsample
        indices = indices[self._start_index + self.rank :
                          self.total_size :
                          self.world_size]
        assert len(indices) == len(self)
        self.refresh_sequence()  # after one epoch, it initializes to 0.

        return iter(indices)
        

    def __len__(self) -> int:
        current_idx_per_rank = int(self._start_index / self.world_size)
        return self.total_samples_per_rank - current_idx_per_rank
