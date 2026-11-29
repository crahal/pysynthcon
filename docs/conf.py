from importlib.metadata import metadata
from pathlib import Path

distribution = metadata("pysynth-control")
project = "PySynthCon"
author = distribution["Author"]
release = distribution["Version"]
extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.mathjax",
]
source_suffix = {".rst": "restructuredtext", ".md": "markdown"}
html_theme = "alabaster"
html_title = f"{project} {release} documentation"
exclude_patterns = ["_build"]
autodoc_member_order = "bysource"
autodoc_typehints = "description"
myst_enable_extensions = ["dollarmath", "colon_fence"]
myst_heading_anchors = 3
html_static_path = []


def render_examples(app, exception):
    """Publish the notebooks with their saved outputs and version-local links."""
    if exception or app.builder.name != "html":
        return

    import nbformat
    from nbconvert import HTMLExporter

    root = Path(app.confdir).parent
    destination = Path(app.outdir) / "notebooks"
    destination.mkdir(exist_ok=True)
    exporter = HTMLExporter(exclude_input_prompt=True, exclude_output_prompt=True)
    for directory in ("empirical_examples", "simulated_examples"):
        for source in sorted((root / directory).glob("*.ipynb")):
            notebook = nbformat.read(source, as_version=4)
            # Highlight Python cells without starting or installing an IPython kernel.
            if notebook.metadata.language_info.get("pygments_lexer") == "ipython3":
                notebook.metadata.language_info.pygments_lexer = "python3"
            for cell in notebook.cells:
                if cell.cell_type == "markdown":
                    for page in app.env.found_docs:
                        cell.source = cell.source.replace(f"../docs/{page}.md", f"../{page}.html")
            gallery_link = nbformat.v4.new_markdown_cell("[PySynthCon examples](../examples.html)")
            notebook.cells.insert(0, gallery_link)
            html, _ = exporter.from_notebook_node(
                notebook, resources={"metadata": {"name": source.stem}}
            )
            (destination / f"{source.stem}.html").write_text(html, encoding="utf-8")


def setup(app):
    app.connect("build-finished", render_examples)
