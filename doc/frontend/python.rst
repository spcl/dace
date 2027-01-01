.. _python-frontend:

DaCe Python Frontend
====================

The DaCe Python frontend is a Python library that parses general Python code and generates SDFGs.
Briefly, it works by parsing the Python AST, preprocessing it into a more suitable form, and then creates a
:doc:`schedule tree </sdfg/schedule_tree>`, which is converted to an SDFG. Upon parsing, Python elements can be (a) parsed to equivalent SDFG components; (b) parsed to
:ref:`Library Nodes <libnodes>` to be subsequently specialized for each platform; or (c) if containing unsupported features
(e.g., recursion), converted into callbacks to the Python interpreter, raising a warning in the process.

There are two versions of the frontend, which share the preprocessing step and the implementations of library functions.
:doc:`pipeline` describes the default one. The classic frontend, which creates the SDFG directly from the AST and is
described in :doc:`parsing`, is available until DaCe 2.1 by setting the :ref:`configuration entry <config>`
``frontend.use_nextgen`` to ``False``. :doc:`differences` lists the programs in which their results differ.

The process of the classic frontend is summarized in the following diagram:

.. image:: images/frontend-steps.png

The preprocessing step is necessary to support certain Python features, such as object-oriented
programming. It is composed of several AST passes that transpile Python into Python:

.. image:: images/preprocess-steps.png

Below, more information can be found on the specifics of Python parsing, the involved classes, and the NumPy
capabilities DaCe provides by default.

.. toctree::
    :maxdepth: 1

    pipeline
    parsing
    preprocessing
    pysupport
    npsupport
    differences
