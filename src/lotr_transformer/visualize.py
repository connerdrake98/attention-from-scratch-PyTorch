"""Visualization helpers (loss curves, etc)

Plots/saves training loss curves
"""
from pathlib import Path
from typing import Iterable, Optional

import matplotlib
import matplotlib.pyplot as plt


def plot_losses(
	losses: Iterable[float],
	path: Optional[str] = None,
	title: str = "Transformer Text Prediction Training",
	ylabel: str = "Label-Smoothed Cross Entropy",
	xlabel: str = "Training steps",
	show: bool = False,
	fmt: Optional[str] = "png",
) -> str:
	"""
	Plot/save training losses

	Args:
		losses: Iterable w/ loss values
		path: Optional path to save the PNG. Default: outputs/losses.png
		title/ylabel/xlabels of plot
		show: If True, try to show the plot
		fmt: Output format (png, svg, pdf, ...)

	Returns:
		Path to the saved file as a string.
	"""
	loss_list = list(losses)

	if path is None:
		path = Path("outputs") / f"losses.{fmt or 'png'}"
	else:
		path = Path(path)
		if path.suffix == "" and fmt:
			path = path.with_suffix(f".{fmt}")
	path.parent.mkdir(parents=True, exist_ok=True)

	try:
		matplotlib.use("Agg")
	except Exception:
		pass

	plt.figure(figsize=(6, 4))
	plt.plot(loss_list, marker="o", linewidth=1)
	plt.title(title)
	plt.ylabel(ylabel)
	plt.xlabel(xlabel)
	plt.grid(alpha=0.3)
	plt.tight_layout()

	save_kwargs = {"dpi": 150}
	if fmt:
		save_kwargs["format"] = fmt
	plt.savefig(path, **save_kwargs)

	if show:
		try:
			plt.show()
		except Exception:
			pass

	plt.close()
	return str(path)

