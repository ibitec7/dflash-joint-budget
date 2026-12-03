from collections import defaultdict

def window_valid(state, k):
    return state[0] > k

def longest_window(arr, k):
    # init the left pointer, the window_state and the best_stats
    left = 0
    window_state = defaultdict(int)
    best_stats = 0

    # now iterate over the right pointer in the arr
    for right in range(len(arr)):
        # start by updating the state
        window_state[arr[right]] += 1

        # now until the window is valid, shrink from the left
        while window_valid(window_state, k):
            window_state[arr[left]] -= 1

            # now delete if the state is nil 
            if window_state[arr[left]] == 0:
                del window_state[arr[left]]

            left += 1

        best_stats = max(best_stats, right - left + 1)

    return best_stats

def shortest_window(arr, k):
    left = 0
    window_state = defaultdict(int)
    best_stats = float('inf')

    for right in range(len(arr)):
        window_state[arr[right]] += 1

        while window_valid(window_state, k):
            best_stats = min(best_stats, right - left + 1)
            window_state[arr[left]] -= 1

            if window_state[arr[left]] == 0:
                del window_state[arr[left]]
            left += 1

    return best_stats if best_stats != float('inf') else 0

if __name__ == "__main__":
    nums = [1, 0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 1, 1, 1, 0, 1, 1, 0, 0, 1]
    k = 2

    print(longest_window(nums, k))
