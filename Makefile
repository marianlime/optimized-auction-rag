.PHONY: cpp diff-test bench clean-cpp

cpp:
	cmake -S cpp -B build -DCMAKE_BUILD_TYPE=Release
	cmake --build build -j

diff-test: cpp
	python3 python/scripts/diff_test_solver.py --cli build/wdp_cli

bench: cpp
	./build/wdp_cli --bench 24 100 1
	./build/wdp_cli --bench 28 100 1
	./build/wdp_cli --bench 32 150 1

clean-cpp:
	rm -rf build
