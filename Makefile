#!/usr/bin/make -f

# ============================================================================
#                              mexopencv Makefile
# ============================================================================
#
# The following configuration parameters are recognized:
#
# WITH_OCTAVE           If set, enables Octave mode as opposed to MATLAB. The
#                       mode determines the default values of MATLAB/Octave
#                       programs. Not set by default, which implies MATLAB.
# MATLABDIR             MATLAB/Octave root directory.
# MATLAB                MATLAB/Octave executable.
# MEX                   MATLAB/Octave MEX compiler frontend.
# MEXEXT                MATLAB/Octave extension of MEX-files.
# PKG_CONFIG_CV_HACK    If set, attempts to fix the output of pkg-config with
#                       OpenCV. Not set by default (no hack).
# PKG_CONFIG_OPENCV     Name of OpenCV pkg-config package. Default opencv5.
# CXXFLAGS              Extra flags passed to the C++ MEX compiler.
# LDFLAGS               Extra flags passed to the linker by the compiler.
# WITH_CONTRIB          If set, enables opencv_contrib modules in addition
#                       to main opencv modules.
#
# The above settings can be defined as shell environment variables and/or
# specified on the command line as arguments to make:
#
#    export VAR=value
#    make VAR=value
#
# The following targets are available:
#
# all      Builds mexopencv.
# contrib  Builds the extra modules. Needs opencv_contrib.
# clean    Deletes the output folder and the intermediate files.
# doc      Generates source documentation using Doxygen.
# test     Run the unit-tests, in Octave when WITH_OCTAVE is set.
# mfiles   Copies the .m files only.
# print-dist  Prints the output folder.
#
# The sources are never written to. The build makes:
#
#    dist/<interpreter>-<os>-<cpu>/+cv    the .m and .mex files (core and
#                                         contrib together), e.g.
#                                         dist/octave-linux-x86_64
#    build/obj-<interpreter>-<os>-<cpu>   objects and libMxArray.a
#
# (DIST and OBJDIR override them.) Put the repository root and the dist folder
# on the path, plus dist/.../+cv/private in Octave. mexopencv.distdir() in
# +mexopencv/ computes the same folder.
#
# Note that the Makefile uses pkg-config to locate OpenCV, so you need to have
# the opencv.pc file accessible from the PKG_CONFIG_PATH environment variable.
#
# Required OpenCV version: >= 5.1.0
#
# ============================================================================

# programs
ifdef WITH_OCTAVE
MATLABDIR ?= /usr
MEX       ?= $(MATLABDIR)/bin/mkoctfile --mex
MATLAB    ?= $(MATLABDIR)/bin/octave-cli --no-gui --no-window-system --no-init-file --quiet
else
MATLABDIR ?= /usr/local/matlab
MEX       ?= $(MATLABDIR)/bin/mex
MATLAB    ?= $(MATLABDIR)/bin/matlab -nodesktop -nodisplay -noFigureWindows -nosplash
endif

# file extensions
OBJEXT ?= o
LIBEXT ?= a
ifdef WITH_OCTAVE
MEXEXT ?= mex
else
MEXEXT ?= $(shell $(MATLABDIR)/bin/mexext)
endif
ifeq ($(MEXEXT),)
    $(error "MEX extension not set")
endif

# output folders, one per interpreter, operating system and CPU
# (keep in sync with +mexopencv/distdir.m)
ifdef WITH_OCTAVE
TAG_INTERP := octave
else
TAG_INTERP := matlab
endif
UNAME_S := $(shell uname -s)
UNAME_M := $(shell uname -m)
ifneq (,$(findstring Linux,$(UNAME_S)))
TAG_OS := linux
else ifneq (,$(findstring Darwin,$(UNAME_S)))
TAG_OS := macos
else ifneq (,$(filter MINGW% MSYS% CYGWIN%,$(UNAME_S)))
TAG_OS := windows
else
TAG_OS := $(shell echo $(UNAME_S) | tr '[:upper:]' '[:lower:]')
endif
TAG_CPU := $(patsubst aarch64,arm64,$(patsubst amd64,x86_64,$(UNAME_M)))
TAG     := $(TAG_INTERP)-$(TAG_OS)-$(TAG_CPU)
DIST    ?= $(CURDIR)/dist/$(TAG)
OBJDIR  ?= $(CURDIR)/build/obj-$(TAG)

# options
PKG_CONFIG_OPENCV ?= opencv5
ifneq (,$(findstring contrib,$(MAKECMDGOALS)))
WITH_CONTRIB       = true
endif

# OpenCV flags
ifneq ($(shell pkg-config --exists --atleast-version=5.1.0 $(PKG_CONFIG_OPENCV); echo $$?), 0)
    $(error "OpenCV 5 package was not found in pkg-config search path")
endif
CV_CFLAGS  := $(shell pkg-config --cflags $(PKG_CONFIG_OPENCV))
CV_LDFLAGS := $(shell pkg-config --libs $(PKG_CONFIG_OPENCV))
# Some modules (e.g. img_hash) are deliberately excluded from opencv_world and
# are built as separate libraries; link them if the build produced any.
OPENCV_LIBDIR := $(shell pkg-config --variable=libdir $(PKG_CONFIG_OPENCV))
ifneq ($(wildcard $(OPENCV_LIBDIR)/libopencv_img_hash.*),)
CV_LDFLAGS += -lopencv_img_hash
endif
ifdef PKG_CONFIG_CV_HACK
LIB_SUFFIX := %.so %.dylib %.a %.la %.dll.a %.dll
CV_LDFLAGS := $(filter-out $(LIB_SUFFIX),$(CV_LDFLAGS)) \
              $(addprefix -L, \
                  $(sort $(dir $(filter $(LIB_SUFFIX),$(CV_LDFLAGS))))) \
              $(patsubst lib%, -l%, \
                  $(basename $(notdir $(filter $(LIB_SUFFIX),$(CV_LDFLAGS)))))
endif

# compiler/linker flags
CXXSTD ?= -std=c++17
ifdef WITH_OCTAVE
ifeq ($(DEBUG),true)
MX_CFLAGS  := -O0 -g
else
MX_CFLAGS  := -O2 -s
endif
else
MX_CFLAGS  := -largeArrayDims -cxx $(CXXSTD)
ifeq ($(DEBUG),true)
MX_CFLAGS  += -g
endif
endif
MX_CFLAGS  += -Iinclude
ifdef WITH_CONTRIB
MX_CFLAGS  += -Iopencv_contrib/include
endif
MX_LDFLAGS := -L$(OBJDIR) -lMxArray
override CXXFLAGS := $(MX_CFLAGS) $(CV_CFLAGS) $(CXXFLAGS)
override LDFLAGS  := $(MX_LDFLAGS) $(CV_LDFLAGS) $(LDFLAGS)

# mkoctfile forwards command-line flags to both the C++ compile and the C
# link driver, where -std=... is invalid. Keep the standard flag in the
# C++-only CXXFLAGS environment variable instead. CXXFLAGS is `override` at
# line 115, so these assignments must also be `override` to take effect when
# CXXFLAGS is passed on the command line.
ifdef WITH_OCTAVE
override CXXSTD := $(if $(filter -std=%,$(CXXFLAGS)),$(firstword $(filter -std=%,$(CXXFLAGS))),$(CXXSTD))
override CXXFLAGS := $(filter-out -std=%,$(CXXFLAGS))
MEX_CXX_ENV = CXXFLAGS="$(CXXSTD) $$CXXFLAGS"
else
MEX_CXX_ENV =
endif

# Configuration fingerprint. The stamp only changes when the toolchain,
# flags, or OpenCV installation change; an unchanged stamp preserves
# timestamps so up-to-date objects and MEX-files are not rebuilt.
CONFIG_STAMP     := $(OBJDIR)/.build-config
CONFIG_OPENCV_ID := $(shell pkg-config --modversion $(PKG_CONFIG_OPENCV) 2>/dev/null)-$(shell pkg-config --variable=libdir $(PKG_CONFIG_OPENCV) 2>/dev/null)
CONFIG_TEXT       = "$(MEX)" "$(CXXFLAGS)" "$(CXXSTD)" "$(LDFLAGS)" "$(WITH_CONTRIB)" "$(PKG_CONFIG_OPENCV)" "$(CONFIG_OPENCV_ID)"

# mexopencv files and targets
HEADERS  := $(wildcard include/*.hpp)
SRCS0    := $(wildcard src/*.cpp)
ifdef WITH_CONTRIB
HEADERS  += $(wildcard opencv_contrib/include/*.hpp)
SRCS0    += $(wildcard opencv_contrib/src/*.cpp)
endif
SRCS1    := $(wildcard src/+cv/*.cpp) \
            $(wildcard src/+cv/private/*.cpp) \
            $(wildcard src/+cv/+test/private/*.cpp)
SRCS2    := $(wildcard opencv_contrib/src/+cv/*.cpp) \
            $(wildcard opencv_contrib/src/+cv/private/*.cpp)
OBJECTS0 := $(patsubst opencv_contrib/src/%,$(OBJDIR)/contrib/%,$(patsubst src/%,$(OBJDIR)/%,$(SRCS0:.cpp=.$(OBJEXT))))
TARGETS0 := $(OBJDIR)/libMxArray.$(LIBEXT)
TARGETS1 := $(patsubst src/+cv/%,$(DIST)/+cv/%,$(SRCS1:.cpp=.$(MEXEXT)))
TARGETS2 := $(patsubst opencv_contrib/src/+cv/%,$(DIST)/+cv/%,$(SRCS2:.cpp=.$(MEXEXT)))

# help and class files, copied next to the MEX-files
MFILES1  := $(wildcard src/+cv/*.m) $(wildcard src/+cv/+test/*.m)
MFILES2  := $(wildcard opencv_contrib/src/+cv/*.m)
MTARGETS1 := $(patsubst src/+cv/%,$(DIST)/+cv/%,$(MFILES1))
MTARGETS2 := $(patsubst opencv_contrib/src/+cv/%,$(DIST)/+cv/%,$(MFILES2))

# core and contrib share the output folder: a name in both would overwrite
ifdef WITH_CONTRIB
DUPLICATES := $(filter $(patsubst src/+cv/%,%,$(SRCS1) $(MFILES1)),\
                       $(patsubst opencv_contrib/src/+cv/%,%,$(SRCS2) $(MFILES2)))
ifneq (,$(strip $(DUPLICATES)))
    $(error "In both core and opencv_contrib: $(DUPLICATES)")
endif
endif

# search path for prerequisites of pattern rules
# Note that VPATH/vpath are designed to find sources, not targets!
# (http://make.mad-scientist.net/papers/how-not-to-use-vpath/)
vpath %.cpp src
vpath %.cpp src/+cv
vpath %.cpp src/+cv/private
vpath %.cpp src/+cv/+test/private
ifdef WITH_CONTRIB
vpath %.cpp opencv_contrib/src
vpath %.cpp opencv_contrib/src/+cv
vpath %.cpp opencv_contrib/src/+cv/private
endif

# special targets
.PHONY: all contrib mfiles clean doc test print-dist FORCE
.SUFFIXES: .cpp .$(OBJEXT) .$(LIBEXT) .$(MEXEXT)

# Always evaluated, but the stamp is only replaced when its content changes,
# so dependents rebuild exactly once per configuration change.
FORCE:
$(CONFIG_STAMP): FORCE
	@mkdir -p $(dir $@)
	@printf '%s\n' $(CONFIG_TEXT) > $@.tmp
	@if [ -f $@ ] && cmp -s $@.tmp $@; then $(RM) $@.tmp; else mv -f $@.tmp $@; fi

# main targets
all: $(TARGETS1) $(MTARGETS1)
contrib: $(TARGETS2) $(MTARGETS2)

# the .m files only (the Docker build compiles first, then copies them)
mfiles: $(MTARGETS1) $(if $(WITH_CONTRIB),$(MTARGETS2))

print-dist:
	@echo $(DIST)

# .m files
$(MTARGETS1): $(DIST)/+cv/%: src/+cv/%
	@mkdir -p $(@D)
	cp $< $@
$(MTARGETS2): $(DIST)/+cv/%: opencv_contrib/src/+cv/%
	@mkdir -p $(@D)
	cp $< $@

# MxArray objects
$(OBJDIR)/%.$(OBJEXT) \
$(OBJDIR)/contrib/%.$(OBJEXT) \
: %.cpp $(HEADERS) $(CONFIG_STAMP)
	@mkdir -p $(@D)
ifdef WITH_OCTAVE
	$(MEX_CXX_ENV) $(MEX) -c $(CXXFLAGS) -o $@ $<
else
	$(MEX_CXX_ENV) $(MEX) -c $(CXXFLAGS) -outdir $(dir $@) $<
endif

# MxArray library
$(TARGETS0): $(OBJECTS0) $(CONFIG_STAMP)
	$(AR) -crs $@ $(OBJECTS0)

# MEX-files
$(DIST)/+cv/%.$(MEXEXT) \
$(DIST)/+cv/private/%.$(MEXEXT) \
$(DIST)/+cv/+test/private/%.$(MEXEXT) \
: %.cpp $(TARGETS0) $(CONFIG_STAMP)
	@mkdir -p $(@D)
ifdef WITH_OCTAVE
	tmp=${@:.$(MEXEXT)=}.tmp.$$$$; \
	$(MEX_CXX_ENV) $(MEX) $(CXXFLAGS) -o $$tmp $< $(LDFLAGS) && \
	mv -f $$tmp.$(MEXEXT) $@ && \
	$(RM) ./$(notdir $(<:.cpp=.$(OBJEXT))); \
	status=$$?; $(RM) $$tmp.$(MEXEXT); exit $$status
else
	tmp=${@:.$(MEXEXT)=}.tmp.$$$$; \
	$(MEX_CXX_ENV) $(MEX) $(CXXFLAGS) -output $$tmp $< $(LDFLAGS) && \
	mv -f $$tmp.$(MEXEXT) $@; \
	status=$$?; $(RM) $$tmp.$(MEXEXT); exit $$status
endif

# other targets
clean:
	$(RM) -r $(DIST) $(OBJDIR) *.$(OBJEXT)

doc:
	doxygen Doxyfile

# test targets
ifdef WITH_CONTRIB
TEST_CONTRIB := true
else
TEST_CONTRIB := false
endif
# Run from the repository root. Octave does not search the private folders of
# a package, so they must be added to the path explicitly.
TEST_CMD := \
	root = pwd; dist = '$(DIST)'; addpath(root, [root '/test'], dist); \
	if exist('OCTAVE_VERSION', 'builtin'), \
	crash_dumps_octave_core(false); more('off'); \
	addpath([dist '/+cv/private']); end, \
	[~,pass] = UnitTest('ContribModules',$(TEST_CONTRIB), 'Verbosity',2); \
	exit(~pass);

test:
ifdef WITH_OCTAVE
	$(MATLAB) --eval "$(TEST_CMD)"
else
	$(MATLAB) -r "$(TEST_CMD)"
endif
