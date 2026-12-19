# SPDX-License-Identifier: Apache-2.0
# GPT-SoVITS on Apple Silicon with MLX: gpt_sovits_server and gpt_sovits_synthesize, no Python at run time.
cmake_minimum_required(VERSION 3.24)
project(mini_gpt_sovits_native LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Note (XXXXRT666): the version of the MLX commit build.sh pins; MLX's version
# does not tell commits of its main branch apart.
set(MINI_GPT_SOVITS_MLX_VERSION 0.32.5)
if(NOT MLX_DIR OR NOT EXISTS "${MLX_DIR}/MLXConfig.cmake")
  message(FATAL_ERROR "Set MLX_DIR to <MLX ${MINI_GPT_SOVITS_MLX_VERSION} install>/share/cmake/MLX: build.sh builds it")
endif()
find_package(MLX ${MINI_GPT_SOVITS_MLX_VERSION} EXACT CONFIG REQUIRED PATHS "${MLX_DIR}" NO_DEFAULT_PATH)

# Note (Jiaxin Deng): civetweb and PCRE2 still declare pre-3.5 minimums.
set(CMAKE_POLICY_VERSION_MINIMUM 3.5)
include(FetchContent)
FetchContent_Declare(
  nlohmann_json
  URL https://github.com/nlohmann/json/releases/download/v3.11.3/json.tar.xz
  URL_HASH SHA256=d6c65aca6b1ed68e7a182f4757257b107ae403032760ed6ef121c9d55e81757d
  EXCLUDE_FROM_ALL)
set(PCRE2_BUILD_PCRE2GREP OFF CACHE BOOL "" FORCE)
set(PCRE2_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(PCRE2_SUPPORT_UNICODE ON CACHE BOOL "" FORCE)
set(PCRE2_SUPPORT_JIT OFF CACHE BOOL "" FORCE)
FetchContent_Declare(
  pcre2
  GIT_REPOSITORY https://github.com/PCRE2Project/pcre2.git
  GIT_TAG 6ae58beca071f13ccfed31d03b3f479ab520639b # pcre2-10.44
  EXCLUDE_FROM_ALL)
set(CIVETWEB_ENABLE_WEBSOCKETS ON CACHE BOOL "" FORCE)
set(CIVETWEB_ENABLE_SSL OFF CACHE BOOL "" FORCE)
set(CIVETWEB_BUILD_TESTING OFF CACHE BOOL "" FORCE)
set(CIVETWEB_ENABLE_SERVER_EXECUTABLE OFF CACHE BOOL "" FORCE)
set(CIVETWEB_ENABLE_CXX OFF CACHE BOOL "" FORCE)
set(CIVETWEB_ENABLE_ASAN OFF CACHE BOOL "" FORCE)
set(CIVETWEB_INSTALL_EXECUTABLE OFF CACHE BOOL "" FORCE)
FetchContent_Declare(
  civetweb
  GIT_REPOSITORY https://github.com/civetweb/civetweb.git
  GIT_TAG d7ba35bbb649209c66e582d5a0244ba988a15159 # v1.16
  EXCLUDE_FROM_ALL)
set(BUILD_SHARED_LIBS OFF)
FetchContent_MakeAvailable(nlohmann_json pcre2 civetweb)

add_library(common STATIC
  src/common/audio.cpp
  src/common/audio_chunks.cpp
  src/common/form.cpp
  src/common/kaldi_fbank.cpp
  src/common/kv_cache.cpp
  src/common/layers.cpp
  src/common/nemo_features.cpp
  src/common/realtime_connection.cpp
  src/common/reference_audio.cpp
  src/common/text.cpp
  src/common/transcription.cpp
  src/common/worker.cpp)
target_include_directories(common PUBLIC src)
target_link_libraries(common PUBLIC mlx nlohmann_json::nlohmann_json pcre2-8-static
  "-framework CoreFoundation")
target_compile_options(common PUBLIC ${MLX_CXX_FLAGS} PRIVATE -Wall -Wextra)
# Note (Jiaxin Deng): reference_audio keeps the no-fused-multiply-add rounding
# it was built with as part of cosyvoice3.
set_source_files_properties(src/common/reference_audio.cpp
  PROPERTIES COMPILE_OPTIONS -ffp-contract=off)
# Note (wilsonzheng0327): the Kaldi mel filters and the Hamming window keep the
# rounding they had in campplus and sensevoice_asr.
set_source_files_properties(src/common/kaldi_fbank.cpp
  PROPERTIES COMPILE_OPTIONS -ffp-contract=off)

add_library(omni_service STATIC src/common/service.cpp src/common/http.cpp)
target_link_libraries(omni_service PUBLIC common civetweb-c-library)
target_compile_options(omni_service PRIVATE -Wall -Wextra)

add_library(asr_service STATIC src/common/asr_service.cpp)
target_link_libraries(asr_service PUBLIC omni_service)
target_compile_options(asr_service PRIVATE -Wall -Wextra)

# The /v1/audio/speech API.
add_library(speech_service STATIC src/common/speech_service.cpp)
target_link_libraries(speech_service PUBLIC asr_service)
target_compile_options(speech_service PRIVATE -Wall -Wextra)

# GPT-SoVITS v2Pro, v2ProPlus, v5dev and v5turbo. The text frontend (Chinese and
# English grapheme to phoneme, G2PW, BERT) is its own library.
add_library(gpt_sovits_text STATIC
  src/gpt_sovits/gpt_sovits_symbols.cpp
  src/gpt_sovits/gpt_sovits_segmenter.cpp
  src/gpt_sovits/gpt_sovits_pinyin.cpp
  src/gpt_sovits/gpt_sovits_bert.cpp
  src/gpt_sovits/gpt_sovits_g2pw.cpp
  src/gpt_sovits/gpt_sovits_chinese_normalization.cpp
  src/gpt_sovits/gpt_sovits_tone_sandhi.cpp
  src/gpt_sovits/gpt_sovits_chinese.cpp
  src/gpt_sovits/gpt_sovits_english_normalization.cpp
  src/gpt_sovits/gpt_sovits_english.cpp
  src/gpt_sovits/gpt_sovits_text.cpp)
target_link_libraries(gpt_sovits_text PUBLIC common PRIVATE OpenCC::OpenCC)
target_compile_options(gpt_sovits_text PRIVATE -Wall -Wextra)
add_library(gpt_sovits STATIC
  src/gpt_sovits/gpt_sovits_checkpoint.cpp
  src/gpt_sovits/gpt_sovits_reference.cpp
  src/gpt_sovits/gpt_sovits_speaker.cpp
  src/gpt_sovits/gpt_sovits_semantic.cpp
  src/gpt_sovits/gpt_sovits_spectral_convolution.cpp
  src/gpt_sovits/gpt_sovits_modules.cpp
  src/gpt_sovits/gpt_sovits_vits.cpp
  src/gpt_sovits/gpt_sovits_dit.cpp
  src/gpt_sovits/gpt_sovits_v5.cpp
  src/gpt_sovits/gpt_sovits_model.cpp)
target_link_libraries(gpt_sovits PUBLIC gpt_sovits_text)
target_compile_options(gpt_sovits PRIVATE -Wall -Wextra)
add_library(gpt_sovits_request STATIC src/gpt_sovits/gpt_sovits_request.cpp)
target_link_libraries(gpt_sovits_request PUBLIC gpt_sovits speech_service)
target_compile_options(gpt_sovits_request PRIVATE -Wall -Wextra)
add_executable(gpt_sovits_server src/gpt_sovits/gpt_sovits_server.cpp)
target_link_libraries(gpt_sovits_server PRIVATE gpt_sovits_request)
target_compile_options(gpt_sovits_server PRIVATE -Wall -Wextra)
add_executable(gpt_sovits_synthesize tools/gpt_sovits_synthesize.cpp)
target_link_libraries(gpt_sovits_synthesize PRIVATE gpt_sovits)
target_compile_options(gpt_sovits_synthesize PRIVATE -Wall -Wextra)
set_target_properties(gpt_sovits_server gpt_sovits_synthesize PROPERTIES
  BUILD_RPATH "${MLX_LIBRARY_DIRS};@loader_path"
  INSTALL_RPATH "@loader_path")
install(TARGETS gpt_sovits_server gpt_sovits_synthesize RUNTIME DESTINATION bin)
# Note (Jiaxin Deng): binaries sit next to libmlx.dylib and mlx.metallib,
# which MLX loads from beside its library; libmlx.dylib loads sibling dylibs
# (libjaccl) via @rpath.
file(GLOB MLX_RUNTIME_FILES "${MLX_LIBRARY_DIRS}/*.dylib" "${MLX_LIBRARY_DIRS}/mlx.metallib")
foreach(runtime_file ${MLX_RUNTIME_FILES})
  file(REAL_PATH "${runtime_file}" resolved_file)
  install(FILES "${resolved_file}" DESTINATION bin)
endforeach()

# The dictionaries the Chinese frontend reads: those of jieba_fast and pypinyin
# as text, and the files OpenCC's converters load.
FetchContent_Declare(
  jieba_fast
  URL https://files.pythonhosted.org/packages/87/6f/9c22f7b0ecc043f8e7d324e30767fdc9ce8d3cf5fd66e60823dd2b84432e/jieba_fast-0.53.tar.gz
  URL_HASH SHA256=e92089d52faa91d51b6a7c1e6e4c4c85064a0e36f6a29257af2254b9e558ddd0)
FetchContent_Declare(
  pypinyin
  URL https://files.pythonhosted.org/packages/b9/7b/4cabc76fcc21c3c7d5c671d8783984d30ac9d3bb387c4ba784fca3cdfa3a/pypinyin-0.55.0-py2.py3-none-any.whl
  URL_HASH SHA256=d53b1e8ad2cdb815fb2cb604ed3123372f5a28c6f447571244aca36fc62a286f)
FetchContent_Declare(
  opencc
  URL https://github.com/BYVoid/OpenCC/releases/download/ver.1.4.2/opencc-1.4.2-opencc-src.tar.xz
  URL_HASH SHA256=a1862de88b38bb825ce73b4852be4159668b83a1a0821249c749769df79b5018
  EXCLUDE_FROM_ALL)
# Note (XXXXRT666): the first Python on PATH, where build.sh puts its own, not a
# macOS framework's or an active Conda environment's. OpenCC's build runs it
# too.
set(Python3_FIND_FRAMEWORK LAST)
set(Python3_FIND_VIRTUALENV STANDARD)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
FetchContent_MakeAvailable(jieba_fast pypinyin opencc)
set(GPT_SOVITS_TEXT_DATA_DIR "${CMAKE_CURRENT_BINARY_DIR}/gpt_sovits_text_data")
set(OPENCC_CONVERTER_FILES
  "${opencc_SOURCE_DIR}/data/config/t2s.json"
  "${opencc_SOURCE_DIR}/data/config/s2tw.json")
foreach(dictionary CJK_Compatibility_Ideographs TSPhrases TSCharactersExt TSCharacters
    STPhrases STPhrases_GeneratedFromRegionalPhrases STCharacters TWVariantsPhrases TWVariants)
  list(APPEND OPENCC_CONVERTER_FILES "${opencc_BINARY_DIR}/data/${dictionary}.ocd2")
endforeach()
# Note (XXXXRT666): another version of a package is extracted under the same
# path, so a file of each is what tells the dictionaries are out of date.
add_custom_command(
  OUTPUT "${GPT_SOVITS_TEXT_DATA_DIR}.stamp"
  COMMAND "${Python3_EXECUTABLE}" -I "${CMAKE_CURRENT_SOURCE_DIR}/scripts/gpt_sovits_text_data.py"
    --jieba "${jieba_fast_SOURCE_DIR}/jieba_fast" --pypinyin "${pypinyin_SOURCE_DIR}/pypinyin"
    --output "${GPT_SOVITS_TEXT_DATA_DIR}"
  COMMAND "${CMAKE_COMMAND}" -E make_directory "${GPT_SOVITS_TEXT_DATA_DIR}/opencc"
  COMMAND "${CMAKE_COMMAND}" -E copy ${OPENCC_CONVERTER_FILES} "${GPT_SOVITS_TEXT_DATA_DIR}/opencc"
  COMMAND "${CMAKE_COMMAND}" -E touch "${GPT_SOVITS_TEXT_DATA_DIR}.stamp"
  DEPENDS scripts/gpt_sovits_text_data.py
    "${jieba_fast_SOURCE_DIR}/jieba_fast/dict.txt"
    "${pypinyin_SOURCE_DIR}/pypinyin/pinyin_dict.json"
    "${pypinyin_SOURCE_DIR}/pypinyin/phrases_dict.json"
    Dictionaries ${OPENCC_CONVERTER_FILES}
  VERBATIM)
add_custom_target(gpt_sovits_text_data ALL DEPENDS "${GPT_SOVITS_TEXT_DATA_DIR}.stamp")
install(DIRECTORY "${GPT_SOVITS_TEXT_DATA_DIR}" DESTINATION bin)
install(FILES ../NOTICE ../LICENSE DESTINATION share/licenses/mini-gpt-sovits)
install(FILES "${pypinyin_SOURCE_DIR}/pypinyin-0.55.0.dist-info/licenses/LICENSE.txt"
  DESTINATION share/licenses/mini-gpt-sovits RENAME pypinyin-MIT.txt)
install(FILES "${opencc_SOURCE_DIR}/deps/marisa-0.3.1/COPYING.md"
  DESTINATION share/licenses/mini-gpt-sovits RENAME marisa-trie-BSD.md)
install(FILES "${opencc_SOURCE_DIR}/deps/darts-clone-0.32h/COPYING.md"
  DESTINATION share/licenses/mini-gpt-sovits RENAME darts-clone-BSD.md)

# The text frontend up to its models; no checkpoint, its argument is
# gpt_sovits_text_data.
add_executable(gpt_sovits_text_test EXCLUDE_FROM_ALL tests/gpt_sovits_text_test.cpp)
target_link_libraries(gpt_sovits_text_test PRIVATE gpt_sovits_text)
target_compile_options(gpt_sovits_text_test PRIVATE -Wall -Wextra)
add_dependencies(gpt_sovits_text_test gpt_sovits_text_data)
add_executable(gpt_sovits_generator_test EXCLUDE_FROM_ALL tests/gpt_sovits_generator_test.cpp)
target_link_libraries(gpt_sovits_generator_test PRIVATE gpt_sovits)
target_compile_options(gpt_sovits_generator_test PRIVATE -Wall -Wextra)
set_target_properties(gpt_sovits_text_test gpt_sovits_generator_test PROPERTIES
  BUILD_RPATH "${MLX_LIBRARY_DIRS};@loader_path")
