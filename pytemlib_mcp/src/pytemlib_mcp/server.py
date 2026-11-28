"""
MCP Server for pyTEMlib - Transmission Electron Microscopy Data Analysis

This server provides MCP tools for analyzing TEM data using the pyTEMlib library.
It exposes key functionalities for file I/O and data analysis.
"""

import argparse
import functools
import json
import os
import sys
import traceback

from fastmcp import FastMCP
from fastmcp.tools import ToolResult
from fastmcp.utilities.types import Image

from pytemlib_mcp.defaults import HOST, MCP_PATH, PORT

try:
    from pyTEMlib import utilities
    PYTEMLIB_AVAILABLE = True
except ImportError as e:
    print(f"Warning: pyTEMlib not available: {e}", file=sys.stderr)
    PYTEMLIB_AVAILABLE = False

mcp = FastMCP("pyTEMlib-MCP")

if PYTEMLIB_AVAILABLE:
    from pytemlib_mcp import analysis as mcp_analysis
else:
    mcp_analysis = None

@mcp.tool()
def calculate_electron_wavelength(voltage: float, unit: str = "nm") -> str:
    """Calculate the relativistic de Broglie wavelength of electrons.

    Parameters:
    - voltage: Acceleration voltage in volts (e.g., 200000 for 200kV)
    - unit: Unit for wavelength ('m', 'mm', 'μm', 'nm', 'A', 'Å', 'pm')

    Returns the wavelength in the specified unit.
    """
    if not PYTEMLIB_AVAILABLE:
        return "pyTEMlib not available"

    try:
        wavelength = utilities.get_wavelength(voltage, unit)
        return f"Electron wavelength at {voltage/1000:.0f}kV: {wavelength:.3f} {unit}"
    except Exception as e:
        return f"Error calculating wavelength: {str(e)}"

@mcp.tool()
def list_supported_file_formats() -> str:
    """List the file formats supported by pyTEMlib for reading TEM data."""
    formats = [
        ".dm3, .dm4 - Digital Micrograph files",
        ".emd - EMD files",
        ".hf5 - HDF5/pyNSID files",
        ".ndata, .h5 - Nion data files",
        ".mrc - MRC image files",
        ".rto - Bruker files",
        ".npy - numpy arrays (1-D spectrum, 2-D image, 3-D image stack)",
        ".csv, .txt, .tsv, .dat, .xy - text spectra (one or two numeric columns)",
        ".msa, .emsa - EMSA/MAS spectra"
    ]
    return "Supported file formats:\n" + "\n".join(f"- {fmt}" for fmt in formats)

@mcp.tool()
def open_tem_file(filename: str) -> str:
    """Open a TEM data file and describe its datasets: key, title, data type, shape and dimensions (name, units).

    Parameters:
    - filename: Path to the TEM data file

    An analysis tool's dataset argument for one of them is "<filename>#<key>".
    """
    if not PYTEMLIB_AVAILABLE:
        return "pyTEMlib not available"

    try:
        if not os.path.exists(filename):
            return f"File not found: {filename}"

        datasets = mcp_analysis.load_datasets(filename)

        result = f"Successfully opened {filename}\n"
        result += f"Found {len(datasets)} datasets:\n"

        for key, dataset in datasets.items():
            result += f"- {key}: {dataset.title} ({dataset.data_type.name})\n"
            if hasattr(dataset, 'shape'):
                result += f"  Shape: {dataset.shape}\n"
            for i in range(dataset.ndim):
                axis = dataset._axes[i]
                result += f"  Dimension {i}: {axis.name} ({axis.units})\n"
        return result
    except mcp_analysis.AnalysisError as e:
        return f"Error opening file: {e.message}"
    except Exception as e:
        return f"Error opening file: {str(e)}\n{traceback.format_exc()}"

@mcp.tool()
def calculate_probe_size(voltage: float, convergence_angle_mrad: float) -> str:
    """Estimate the electron probe size as the Airy disk radius 0.61 λ / α (aberrations ignored).

    Parameters:
    - voltage: Acceleration voltage in volts
    - convergence_angle_mrad: Convergence angle in milliradians
    """
    if not PYTEMLIB_AVAILABLE:
        return "pyTEMlib not available"

    try:
        convergence_angle_rad = convergence_angle_mrad / 1000.0
        wavelength = utilities.get_wavelength(voltage)
        probe_size = 0.61 * wavelength / convergence_angle_rad

        return f"Estimated probe size at {voltage/1000:.0f}kV with {convergence_angle_mrad}mrad convergence: {probe_size*1e9:.1f} nm"

    except Exception as e:
        return f"Error calculating probe size: {str(e)}"

READ_ONLY_HINT = {"readOnlyHint": True}


def _register_analysis_tool(function):
    """Register one pytemlib_mcp.analysis function as a read-only MCP tool with its own name, signature and docstring.

    A result that carries an image (key ``_png``) becomes its dict plus a PNG image content block.
    """

    @functools.wraps(function)
    def run(*args, **kwargs):
        result = function(*args, **kwargs)
        if isinstance(result, dict) and "_png" in result:
            png = result.pop("_png")
            return ToolResult(content=[json.dumps(result), Image(data=png, format="png")], structured_content=result)
        return result

    mcp.tool(annotations=READ_ONLY_HINT)(run)


if PYTEMLIB_AVAILABLE:
    # Each takes a dataset reference ("path" or "path#key"), returns a dict, and refuses with {"error": {"code", "message"}}.
    for _function in mcp_analysis.READ_ONLY_TOOLS:
        _register_analysis_tool(_function)


def main(argv=None):
    """Run the server; options default to the PYTEMLIB_MCP_* environment variables, then SSE on HOST:PORT at MCP_PATH."""
    args = parse_args(argv)
    print(f"Starting pyTEMlib MCP Server ({args.transport})...", file=sys.stderr)
    if args.transport == "stdio":
        mcp.run(transport="stdio")
        return
    mcp.run(transport=args.transport, host=args.host, port=args.port, path=args.path)


def parse_args(argv=None):
    """Server options from the command line, defaulting to environment variables."""
    parser = argparse.ArgumentParser(description="pyTEMlib MCP server")
    parser.add_argument("--transport", choices=["sse", "http", "streamable-http", "stdio"],
                        default=os.environ.get("PYTEMLIB_MCP_TRANSPORT", "sse"),
                        help="MCP transport (env PYTEMLIB_MCP_TRANSPORT, default sse)")
    parser.add_argument("--host", default=os.environ.get("PYTEMLIB_MCP_HOST", HOST),
                        help=f"Bind address; 0.0.0.0 exposes the server on your network "
                             f"(env PYTEMLIB_MCP_HOST, default {HOST})")
    parser.add_argument("--port", type=int, default=int(os.environ.get("PYTEMLIB_MCP_PORT", PORT)),
                        help=f"Port (env PYTEMLIB_MCP_PORT, default {PORT})")
    parser.add_argument("--path", default=os.environ.get("PYTEMLIB_MCP_PATH", MCP_PATH),
                        help=f"URL path (env PYTEMLIB_MCP_PATH, default {MCP_PATH})")
    return parser.parse_args(argv)


if __name__ == "__main__":
    main()
