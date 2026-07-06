import logging
import pickle
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
__all__ = ['MMDataLoader']
logger = logging.getLogger('MMSA')


class MMDataset(Dataset):
    def __init__(self, args, mode='train'):
        self.mode = mode
        self.args = args
        self.use_bert = bool(getattr(args, 'use_bert', False))
        self._init_corruption_cfg()
        DATASET_MAP = {
            'mosi': self.__init_mosi,
            'mosei': self.__init_mosei,
        }
        DATASET_MAP[args['dataset_name']]()

    def _init_corruption_cfg(self):
        self.corrupt_split = str(getattr(self.args, 'corrupt_split', 'test') or 'test').lower()
        self.corrupt_modality = str(getattr(self.args, 'corrupt_modality', 'none') or 'none').lower()
        self.corrupt_type = str(getattr(self.args, 'corrupt_type', 'none') or 'none').lower()
        self.corrupt_ratio = float(getattr(self.args, 'corrupt_ratio', 0.0) or 0.0)
        self.corrupt_std = float(getattr(self.args, 'corrupt_std', 0.0) or 0.0)
        self.corrupt_seed = int(getattr(self.args, 'corrupt_seed', 2026) or 2026)
        self.text_mask_id = int(getattr(self.args, 'text_mask_id', 103) or 103)
        self.apply_corruption = (
            self.mode == self.corrupt_split
            and self.corrupt_modality in {'text', 'vision', 'audio'}
            and self.corrupt_type != 'none'
            and (self.corrupt_ratio > 0 or self.corrupt_std > 0)
        )
        if self.apply_corruption:
            logger.info(
                f"[{self.mode}] Applying test-time corruption: modality={self.corrupt_modality}, "
                f"type={self.corrupt_type}, ratio={self.corrupt_ratio}, std={self.corrupt_std}, seed={self.corrupt_seed}"
            )

    def _sample_rng(self, index, modality_name):
        offsets = {'text': 11, 'audio': 23, 'vision': 37}
        return np.random.RandomState(self.corrupt_seed + index * 97 + offsets.get(modality_name, 0))

    def _corrupt_sequence_features(self, x, rng):
        # x: (T, D)
        x = np.array(x, copy=True)
        if self.corrupt_type in {'dropout', 'feature_dropout'}:
            mask = rng.rand(x.shape[0], 1) >= self.corrupt_ratio
            x = x * mask.astype(x.dtype)
        elif self.corrupt_type == 'gaussian':
            noise = rng.normal(loc=0.0, scale=self.corrupt_std, size=x.shape).astype(x.dtype)
            x = x + noise
        elif self.corrupt_type in {'time_mask', 'span_mask'}:
            T = x.shape[0]
            span = max(1, int(round(T * self.corrupt_ratio)))
            span = min(span, T)
            start = 0 if T == span else rng.randint(0, T - span + 1)
            x[start:start + span] = 0
        else:
            raise ValueError(f"Unsupported corruption type for feature modality: {self.corrupt_type}")
        return x.astype(np.float32)

    def _corrupt_text_bert(self, text, rng):
        # text: (3, seq_len) => [input_ids, attention_mask, token_type_ids]
        text = np.array(text, copy=True)
        input_ids = text[0]
        input_mask = text[1]

        valid_positions = np.where(input_mask > 0)[0]
        if len(valid_positions) == 0:
            return text.astype(np.float32)

        special_ids = {0, 101, 102}  # pad, [CLS], [SEP] for bert-base-uncased
        candidate_positions = [pos for pos in valid_positions.tolist() if int(input_ids[pos]) not in special_ids]
        if len(candidate_positions) == 0:
            return text.astype(np.float32)

        if self.corrupt_type in {'token_mask', 'dropout', 'feature_dropout'}:
            chosen = [p for p in candidate_positions if rng.rand() < self.corrupt_ratio]
            if len(chosen) == 0:
                chosen = [candidate_positions[rng.randint(0, len(candidate_positions))]]
            text[0, chosen] = self.text_mask_id
        elif self.corrupt_type in {'time_mask', 'span_mask'}:
            n = max(1, int(round(len(candidate_positions) * self.corrupt_ratio)))
            n = min(n, len(candidate_positions))
            start = 0 if len(candidate_positions) == n else rng.randint(0, len(candidate_positions) - n + 1)
            chosen = candidate_positions[start:start + n]
            text[0, chosen] = self.text_mask_id
        else:
            raise ValueError(
                "For BERT text inputs, supported corruption types are token_mask / dropout / time_mask. "
                f"Got: {self.corrupt_type}"
            )
        return text.astype(np.float32)

    def _corrupt_text_features(self, text, rng):
        # non-BERT text features: (T, D)
        return self._corrupt_sequence_features(text, rng)

    def _apply_corruption_if_needed(self, index, sample):
        if not self.apply_corruption:
            return sample
        modality = self.corrupt_modality
        rng = self._sample_rng(index, modality)

        if modality == 'text':
            text_np = sample['text'].numpy()
            if self.use_bert:
                text_np = self._corrupt_text_bert(text_np, rng)
            else:
                text_np = self._corrupt_text_features(text_np, rng)
            sample['text'] = torch.from_numpy(text_np)
        elif modality == 'audio':
            audio_np = self._corrupt_sequence_features(sample['audio'].numpy(), rng)
            sample['audio'] = torch.from_numpy(audio_np)
        elif modality == 'vision':
            vision_np = self._corrupt_sequence_features(sample['vision'].numpy(), rng)
            sample['vision'] = torch.from_numpy(vision_np)
        return sample

    def __init_mosi(self):
        with open(self.args['featurePath'], 'rb') as f:
            data = pickle.load(f)
        if 'use_bert' in self.args and self.args['use_bert']:
            self.text = data[self.mode]['text_bert'].astype(np.float32)
        else:
            self.text = data[self.mode]['text'].astype(np.float32)
        self.vision = data[self.mode]['vision'].astype(np.float32)
        self.audio = data[self.mode]['audio'].astype(np.float32)
        self.raw_text = data[self.mode]['raw_text']
        self.ids = data[self.mode]['id']

        if self.args['feature_T'] != "":
            with open(self.args['feature_T'], 'rb') as f:
                data_T = pickle.load(f)
            if 'use_bert' in self.args and self.args['use_bert']:
                self.text = data_T[self.mode]['text_bert'].astype(np.float32)
                self.args['feature_dims'][0] = 768
            else:
                self.text = data_T[self.mode]['text'].astype(np.float32)
                self.args['feature_dims'][0] = self.text.shape[2]
        if self.args['feature_A'] != "":
            with open(self.args['feature_A'], 'rb') as f:
                data_A = pickle.load(f)
            self.audio = data_A[self.mode]['audio'].astype(np.float32)
            self.args['feature_dims'][1] = self.audio.shape[2]
        else:
            data_A = None
        if self.args['feature_V'] != "":
            with open(self.args['feature_V'], 'rb') as f:
                data_V = pickle.load(f)
            self.vision = data_V[self.mode]['vision'].astype(np.float32)
            self.args['feature_dims'][2] = self.vision.shape[2]
        else:
            data_V = None

        self.labels = {
            'M': np.array(data[self.mode]['regression_labels']).astype(np.float32)
        }

        logger.info(f"{self.mode} samples: {self.labels['M'].shape}")

        if not self.args['need_data_aligned']:
            if self.args['feature_A'] != "" and data_A is not None:
                if 'audio_lengths' in data_A[self.mode]:
                    self.audio_lengths = list(data_A[self.mode]['audio_lengths'])
                else:
                    a = self.audio
                    L = a.shape[1] if isinstance(a, np.ndarray) and a.ndim >= 2 else (len(a[0]) if len(a) > 0 else 0)
                    self.audio_lengths = [L] * len(a)
            else:
                if 'audio_lengths' in data[self.mode]:
                    self.audio_lengths = data[self.mode]['audio_lengths']
                else:
                    a = self.audio
                    L = a.shape[1] if isinstance(a, np.ndarray) and a.ndim >= 2 else (len(a[0]) if len(a) > 0 else 0)
                    self.audio_lengths = [L] * len(a)

            if self.args['feature_V'] != "" and data_V is not None:
                if 'vision_lengths' in data_V[self.mode]:
                    self.vision_lengths = list(data_V[self.mode]['vision_lengths'])
                else:
                    v = self.vision
                    L = v.shape[1] if isinstance(v, np.ndarray) and v.ndim >= 2 else (len(v[0]) if len(v) > 0 else 0)
                    self.vision_lengths = [L] * len(v)
            else:
                if 'vision_lengths' in data[self.mode]:
                    self.vision_lengths = data[self.mode]['vision_lengths']
                else:
                    v = self.vision
                    L = v.shape[1] if isinstance(v, np.ndarray) and v.ndim >= 2 else (len(v[0]) if len(v) > 0 else 0)
                    self.vision_lengths = [L] * len(v)

        self.audio[self.audio == -np.inf] = 0

        if 'need_normalized' in self.args and self.args['need_normalized']:
            self.__normalize()

    def __init_mosei(self):
        return self.__init_mosi()

    def __init_sims(self):
        return self.__init_mosi()

    def __truncate(self):
        def do_truncate(modal_features, length):
            if length == modal_features.shape[1]:
                return modal_features
            truncated_feature = []
            padding = np.array([0 for i in range(modal_features.shape[2])])
            for instance in modal_features:
                for index in range(modal_features.shape[1]):
                    if ((instance[index] == padding).all()):
                        if (index + length >= modal_features.shape[1]):
                            truncated_feature.append(instance[index:index + 20])
                            break
                    else:
                        truncated_feature.append(instance[index:index + 20])
                        break
            truncated_feature = np.array(truncated_feature)
            return truncated_feature

        text_length, audio_length, video_length = self.args['seq_lens']
        self.vision = do_truncate(self.vision, video_length)
        self.text = do_truncate(self.text, text_length)
        self.audio = do_truncate(self.audio, audio_length)

    def __normalize(self):
        self.vision = np.transpose(self.vision, (1, 0, 2))
        self.audio = np.transpose(self.audio, (1, 0, 2))
        self.vision = np.mean(self.vision, axis=0, keepdims=True)
        self.audio = np.mean(self.audio, axis=0, keepdims=True)

        self.vision[self.vision != self.vision] = 0
        self.audio[self.audio != self.audio] = 0

        self.vision = np.transpose(self.vision, (1, 0, 2))
        self.audio = np.transpose(self.audio, (1, 0, 2))

    def __len__(self):
        return len(self.labels['M'])

    def get_seq_len(self):
        if 'use_bert' in self.args and self.args['use_bert']:
            return (self.text.shape[2], self.audio.shape[1], self.vision.shape[1])
        else:
            return (self.text.shape[1], self.audio.shape[1], self.vision.shape[1])

    def get_feature_dim(self):
        return self.text.shape[2], self.audio.shape[2], self.vision.shape[2]

    def __getitem__(self, index):
        sample = {
            'raw_text': self.raw_text[index],
            'text': torch.tensor(self.text[index], dtype=torch.float32),
            'audio': torch.tensor(self.audio[index], dtype=torch.float32),
            'vision': torch.tensor(self.vision[index], dtype=torch.float32),
            'index': index,
            'id': self.ids[index],
            'labels': {k: torch.tensor(v[index].reshape(-1), dtype=torch.float32) for k, v in self.labels.items()}
        }
        if not self.args['need_data_aligned']:
            sample['audio_lengths'] = self.audio_lengths[index]
            sample['vision_lengths'] = self.vision_lengths[index]
        sample = self._apply_corruption_if_needed(index, sample)
        return sample


def MMDataLoader(args, num_workers):
    datasets = {
        'train': MMDataset(args, mode='train'),
        'valid': MMDataset(args, mode='valid'),
        'test': MMDataset(args, mode='test')
    }

    if 'seq_lens' in args:
        args['seq_lens'] = datasets['train'].get_seq_len()

    dataLoader = {
        ds: DataLoader(
            datasets[ds],
            batch_size=args['batch_size'],
            num_workers=num_workers,
            shuffle=(ds == 'train')
        )
        for ds in datasets.keys()
    }

    return dataLoader