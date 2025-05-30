# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information
import os
import sys
sys.path.insert(0, os.path.abspath('../'))  # 根据项目路径调整

project = 'Hi2RL'
copyright = '2025, ocean'
author = 'ocean'
release = 'v17'

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = [
    'sphinx.ext.autodoc',       # 自动生成 API 文档
    'sphinx.ext.viewcode',      # 添加源代码链接
    'sphinx.ext.napoleon',      # 支持 Google/NumPy 风格文档字符串
]

templates_path = ['_templates']
exclude_patterns = [
    'libMultiRobotPlanning/*',
    'CASE',
    'demo_frames',
    'logs',
    'params',
    'video_frames',
    'build/*',
]



# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

# html_theme = 'alabaster'
html_theme = 'sphinx_rtd_theme'
html_static_path = ['_static']
