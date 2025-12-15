import io
import zipfile
from itertools import zip_longest
from pathlib import Path

import datasets
from datasets.features import Sequence

_URL = "http://yanran.li/files/ijcnlp_dailydialog.zip"

_DESCRIPTION = """
The DailyDialog dataset as provided in the original form with a bit of preprocessing applied to enable fast prototyping.
The splits are as in the original distribution.
"""

_CITATION = """
@inproceedings{li2017dailydialog,
  title={DailyDialog: A Manually Labelled Multi-turn Dialogue Dataset},
  author={Li, Yanran and Su, Hui and Shen, Xiaoyu and Li, Wenjie and Cao, Ziqiang and Niu, Shuzi},
  booktitle={Proceedings of the Eighth International Joint Conference on Natural Language Processing (Volume 1: Long Papers)},
  pages={986--995},
  year={2017}
}
"""

_LICENSE = "Like the original DailyDialogue dataset, this dataset is released under the CC BY-NC-SA 4.0."
_HOMEPAGE = "http://yanran.li/dailydialog"

# Label mappings
act_label = {
    "0": "__dummy__",
    "1": "inform",
    "2": "question",
    "3": "directive",
    "4": "commissive",
}

emotion_label = {
    "0": "no emotion",
    "1": "anger",
    "2": "disgust",
    "3": "fear",
    "4": "happiness",
    "5": "sadness",
    "6": "surprise",
}

# Reverse mapping for easier lookup
act_label_reverse = {v: k for k, v in act_label.items()}
emotion_label_reverse = {v: k for k, v in emotion_label.items()}


class DailyDialog(datasets.GeneratorBasedBuilder):
    """
    The DailyDialog dataset as provided in the original form with a bit of preprocessing applied to enable fast prototyping.
    The splits are as in the original distribution.
    """

    VERSION = datasets.Version("1.0.0")
    BUILDER_CONFIGS = [
        datasets.BuilderConfig(
            name="full", version=VERSION, description="The full dataset."
        )
    ]

    def _info(self):
        return datasets.DatasetInfo(
            description=_DESCRIPTION,
            features=datasets.Features(
                {
                    "id": datasets.Value("string"),
                    "acts": Sequence(datasets.Value("int8")),
                    "emotions": Sequence(datasets.Value("int8")),
                    "utterances": Sequence(datasets.Value("string")),
                }
            ),
            citation=_CITATION,
            license=_LICENSE,
            homepage=_HOMEPAGE,
        )

    def _split_generators(self, dl_manager: datasets.DownloadManager):
        data_path = dl_manager.download_and_extract(_URL)
        data_dir = data_path  # The extracted directory

        return [
            datasets.SplitGenerator(
                name=datasets.Split.TRAIN,
                gen_kwargs={"data_dir": data_dir, "split_name": "train"},
            ),
            datasets.SplitGenerator(
                name=datasets.Split.VALIDATION,
                gen_kwargs={"data_dir": data_dir, "split_name": "validation"},
            ),
            datasets.SplitGenerator(
                name=datasets.Split.TEST,
                gen_kwargs={"data_dir": data_dir, "split_name": "test"},
            ),
        ]

    def _generate_examples(self, data_dir: str, split_name: str):
        import os

        # Construct file paths for this split
        split_dir = os.path.join(data_dir, "ijcnlp_dailydialog", split_name)

        # Find the files in the split directory
        acts_file = None
        emotions_file = None
        utterances_file = None

        for filename in os.listdir(split_dir):
            if "act" in filename.lower():
                acts_file = os.path.join(split_dir, filename)
            elif "emotion" in filename.lower():
                emotions_file = os.path.join(split_dir, filename)
            elif "dialogues" in filename.lower():
                utterances_file = os.path.join(split_dir, filename)

        if not all([acts_file, emotions_file, utterances_file]):
            raise FileNotFoundError(f"Could not find all required files in {split_dir}")

        # Read the files
        with open(acts_file, 'r', encoding='utf-8') as af, \
             open(emotions_file, 'r', encoding='utf-8') as ef, \
             open(utterances_file, 'r', encoding='utf-8') as uf:

            sentinel = object()

            for idx, combo in enumerate(
                zip_longest(
                    af, ef, uf, fillvalue=sentinel
                )
            ):
                if sentinel in combo:
                    raise ValueError("Iterables have different lengths")

                acts, emos, utts = combo

                # Skip empty lines
                if not acts.strip() or not emos.strip() or not utts.strip():
                    continue

                acts = [int(a.strip()) for a in acts.strip().split(" ") if a.strip()]
                emos = [int(a.strip()) for a in emos.strip().split(" ") if a.strip()]
                utts = [
                    a.strip() for a in utts.strip().strip("__eou__").split("__eou__") if a.strip()
                ]

                lens = dict(utts_len=len(utts), acts_len=len(acts), emos_len=len(emos))

                assert len(utts) == len(acts), lens
                assert len(acts) == len(emos), lens

                item = {
                    "id": f"{split_name}_{idx}",
                    "acts": acts,
                    "emotions": emos,
                    "utterances": utts,
                }

                yield item["id"], item


def preview_dailydialog_data(dataset, split="train", n_samples=5, visualize=True, save_plots=False):
    """
    Preview DailyDialog dataset with comprehensive statistics and visualization

    Args:
        dataset: HuggingFace dataset object
        split: Which split to preview
        n_samples: Number of samples to display
        visualize: Whether to create visualizations
        save_plots: Whether to save plots to disk
    """
    import textwrap
    import pandas as pd
    import matplotlib.pyplot as plt
    from collections import Counter

    print("=" * 80)
    print(f"DAILYDIALOG DATASET PREVIEW - {split.upper()} SPLIT")
    print("=" * 80)

    # Basic statistics
    print(f"\n📊 DATASET STATISTICS:")
    print(f"   Total samples: {len(dataset):,}")

    # Calculate additional statistics
    total_turns = 0
    turn_lengths = []
    all_acts = []
    all_emotions = []

    for sample in dataset:
        n_turns = len(sample['utterances'])
        total_turns += n_turns
        turn_lengths.append(n_turns)
        # Convert act/emotion codes to labels
        all_acts.extend([act_label[str(act)] for act in sample['acts']])
        all_emotions.extend([emotion_label[str(emotion)] for emotion in sample['emotions']])

    print(f"   Total turns: {total_turns:,}")
    print(f"   Average turns per dialog: {total_turns/len(dataset):.2f}")
    print(f"   Max turns: {max(turn_lengths)}")
    print(f"   Min turns: {min(turn_lengths)}")

    # Act distribution
    act_counts = Counter(all_acts)
    print(f"\n🎭 ACT TYPE DISTRIBUTION:")
    for act, count in sorted(act_counts.items(), key=lambda x: x[1], reverse=True):
        percentage = (count / len(all_acts)) * 100
        print(f"   {act:12s}: {count:6,d} ({percentage:5.1f}%)")

    # Emotion distribution
    emotion_counts = Counter(all_emotions)
    print(f"\n😊 EMOTION DISTRIBUTION:")
    for emotion, count in sorted(emotion_counts.items(), key=lambda x: x[1], reverse=True):
        percentage = (count / len(all_emotions)) * 100
        print(f"   {emotion:15s}: {count:6,d} ({percentage:5.1f}%)")

    # Sample previews
    print(f"\n{'📝 SAMPLE DIALOGS ':=^80}")
    for i in range(min(n_samples, len(dataset))):
        sample = dataset[i]
        print(f"\n{' Dialog ' + str(i+1) + ' ':-^80}")
        print(f"Dialog ID: {sample['id']}")
        print(f"Number of turns: {len(sample['utterances'])}")
        print("-" * 80)

        for turn_idx, (utterance, act_code, emotion_code) in enumerate(zip(sample['utterances'], sample['acts'], sample['emotions'])):
            # Convert codes to labels
            act_label_str = act_label[str(act_code)]
            emotion_label_str = emotion_label[str(emotion_code)]

            # Wrap long utterances
            wrapped_utterance = textwrap.fill(utterance, width=75, subsequent_indent='  ')

            print(f"\nTurn {turn_idx + 1}:")
            print(f"  🗣️  {wrapped_utterance}")
            print(f"  🎭 Act: {act_label_str:15s} | 😊 Emotion: {emotion_label_str}")

        print("-" * 80)

    # Word count statistics
    print(f"\n{'📈 TURN LENGTH ANALYSIS ':=^80}")
    word_counts_per_turn = []
    for sample in dataset:
        for utterance in sample['utterances']:
            word_counts_per_turn.append(len(utterance.split()))

    if word_counts_per_turn:
        avg_words = sum(word_counts_per_turn) / len(word_counts_per_turn)
        max_words = max(word_counts_per_turn)
        min_words = min(word_counts_per_turn)

        print(f"   Average words per turn: {avg_words:.1f}")
        print(f"   Max words in a turn: {max_words}")
        print(f"   Min words in a turn: {min_words}")
        print(f"   Total words in dataset: {sum(word_counts_per_turn):,}")

    # Visualizations
    if visualize:
        print(f"\n{'📊 CREATING VISUALIZATIONS ':=^80}")

        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        fig.suptitle(f'DailyDialog Dataset Analysis - {split.upper()} Split', fontsize=16, fontweight='bold')

        # 1. Turn length distribution
        axes[0, 0].hist(turn_lengths, bins=30, edgecolor='black', alpha=0.7)
        axes[0, 0].set_title('Distribution of Turns per Dialog')
        axes[0, 0].set_xlabel('Number of Turns')
        axes[0, 0].set_ylabel('Frequency')
        axes[0, 0].grid(True, alpha=0.3)

        # 2. Act type distribution (bar chart)
        acts_sorted = [act for act, _ in sorted(act_counts.items(), key=lambda x: x[1], reverse=True)]
        counts_sorted = [act_counts[a] for a in acts_sorted]
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
        axes[0, 1].bar(acts_sorted, counts_sorted, color=colors[:len(acts_sorted)])
        axes[0, 1].set_title('Act Type Distribution')
        axes[0, 1].set_xlabel('Act Type')
        axes[0, 1].set_ylabel('Count')
        axes[0, 1].tick_params(axis='x', rotation=45)

        # 3. Emotion distribution (pie chart)
        emotions_to_show = 7  # Show all emotions
        emotion_labels = [emotion for emotion, _ in sorted(emotion_counts.items(), key=lambda x: x[1], reverse=True)[:emotions_to_show]]
        emotion_values = [emotion_counts[e] for e in emotion_labels]
        axes[0, 2].pie(emotion_values, labels=emotion_labels, autopct='%1.1f%%',
                      colors=plt.cm.Set3.colors, startangle=90)
        axes[0, 2].set_title('Emotion Distribution')

        # 4. Word count per turn
        axes[1, 0].hist(word_counts_per_turn, bins=50, edgecolor='black', alpha=0.7, color='green')
        axes[1, 0].set_title('Word Count per Turn')
        axes[1, 0].set_xlabel('Words per Turn')
        axes[1, 0].set_ylabel('Frequency')
        axes[1, 0].grid(True, alpha=0.3)
        axes[1, 0].set_xlim(0, min(100, max(word_counts_per_turn) + 10))

        # 5. Act vs Emotion heatmap
        act_emotion_counts = pd.crosstab(pd.Series(all_acts), pd.Series(all_emotions))
        im = axes[1, 1].imshow(act_emotion_counts.values, cmap='YlOrRd', aspect='auto')
        axes[1, 1].set_title('Act vs Emotion Co-occurrence')
        axes[1, 1].set_xlabel('Emotion')
        axes[1, 1].set_ylabel('Act')
        axes[1, 1].set_xticks(range(len(emotion_label.values())))
        axes[1, 1].set_xticklabels(list(emotion_label.values()), rotation=45, ha='right')
        axes[1, 1].set_yticks(range(len(act_label.values())))
        axes[1, 1].set_yticklabels(list(act_label.values()))
        plt.colorbar(im, ax=axes[1, 1])

        # 6. Turn length vs word count scatter
        turn_word_data = []
        for sample in dataset:
            n_turns = len(sample['utterances'])
            avg_words = sum(len(u.split()) for u in sample['utterances']) / n_turns if n_turns > 0 else 0
            turn_word_data.append((n_turns, avg_words))

        turns, avg_words = zip(*turn_word_data)
        scatter = axes[1, 2].scatter(turns, avg_words, alpha=0.5, s=20, c='purple')
        axes[1, 2].set_title('Turns vs Avg Words per Turn')
        axes[1, 2].set_xlabel('Number of Turns')
        axes[1, 2].set_ylabel('Average Words per Turn')
        axes[1, 2].grid(True, alpha=0.3)

        plt.tight_layout()

        if save_plots:
            plot_filename = f"dailydialog_{split}_analysis.png"
            plt.savefig(plot_filename, dpi=300, bbox_inches='tight')
            print(f"   ✅ Plots saved to: {plot_filename}")

        plt.show()

    print("\n" + "=" * 80)
    print("✅ PREVIEW COMPLETE")
    print("=" * 80)


def main():
    """
    Main function to load and preview the DailyDialog dataset
    """
    import argparse

    parser = argparse.ArgumentParser(description='Load and preview DailyDialog dataset')
    parser.add_argument('--split', type=str, default='train',
                       choices=['train', 'validation', 'test'],
                       help='Dataset split to preview (default: train)')
    parser.add_argument('--n_samples', type=int, default=5,
                       help='Number of sample dialogs to display (default: 5)')
    parser.add_argument('--no_visualize', action='store_true',
                       help='Disable visualizations')
    parser.add_argument('--save_plots', action='store_true',
                       help='Save plots to disk')
    parser.add_argument('--cache_dir', type=str, default=None,
                       help='Cache directory for dataset (default: ~/.cache/huggingface/datasets)')

    args = parser.parse_args()

    print("🚀 Loading DailyDialog dataset...")

    # Load the dataset
    dataset = datasets.load_dataset(
        __file__,  # Load from this script
        split=args.split,
        cache_dir=args.cache_dir,
        trust_remote_code=True  # Required for custom dataset loading scripts
    )

    print(f"✅ Loaded {args.split} split with {len(dataset)} samples")

    # Preview the dataset
    preview_dailydialog_data(
        dataset=dataset,
        split=args.split,
        n_samples=args.n_samples,
        visualize=not args.no_visualize,
        save_plots=args.save_plots
    )


if __name__ == "__main__":
    main()