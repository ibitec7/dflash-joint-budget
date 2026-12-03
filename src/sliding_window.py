from collections import defaultdict

def window_valid(state, k):
    return state[0] > k

def longest_window(arr, k):
    # we initialize the window state, the left pointer and the best_stats
    left = 0
    window_state = defaultdict(int)
    best_stats = float('-inf')

    # now we start iterating the right pointer through the array
    for right in range(len(arr)):
        window_state[arr[right]] += 1

        # now check if the window is valid, if not then keep shrinking from the left till the window is valid
        while window_valid(window_state, k):
            window_state[arr[left]] -= 1

            if window_state[arr[left]] == 0:
                del window_state[arr[left]]

            left += 1

        best_stats = max(best_stats, right - left + 1)

    return best_stats

if __name__ == "__main__":
    nums = [1, 0, 0, 1, 0, 1, 1, 0, 0, 1, 1, 1, 1, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1, 0, 1, 0]
    k = 2

    print(longest_window(nums, k))
