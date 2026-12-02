# TeX Live profile for the Documents service (compile_latex). Used by scripts/install_texlive.sh.
# Full scheme (every CTAN package and font: fontawesome5, moderncv, FiraSans, ...) without docs or sources,
# so builds never download anything. The tree is relocatable: the sandbox mounts it read-only at /opt/texlive.
selected_scheme scheme-full
TEXDIR ~/llm-envs/docs/texlive/2026
TEXMFLOCAL ~/llm-envs/docs/texlive/texmf-local
TEXMFSYSCONFIG ~/llm-envs/docs/texlive/2026/texmf-config
TEXMFSYSVAR ~/llm-envs/docs/texlive/2026/texmf-var
TEXMFCONFIG ~/llm-envs/docs/texlive/user/texmf-config
TEXMFVAR ~/llm-envs/docs/texlive/user/texmf-var
TEXMFHOME ~/llm-envs/docs/texlive/user/texmf
binary_x86_64-linux 1
instopt_adjustpath 0
instopt_adjustrepo 0
instopt_letter 0
instopt_portable 0
instopt_write18_restricted 1
tlpdbopt_autobackup 0
tlpdbopt_create_formats 1
tlpdbopt_generate_updmap 0
tlpdbopt_install_docfiles 0
tlpdbopt_install_srcfiles 0
tlpdbopt_post_code 1
tlpdbopt_sys_bin ~/llm-envs/docs/texlive/nolinks/bin
tlpdbopt_sys_info ~/llm-envs/docs/texlive/nolinks/info
tlpdbopt_sys_man ~/llm-envs/docs/texlive/nolinks/man
