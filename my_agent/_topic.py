# -*- coding: utf-8 -*-
"""
@version: 1.0
@author: liuyunpeng
@Mail: liuyunpeng@richinfo.cn
@Software:PyCharm
@file: test_topic.py
@time:2026/2/2 9:16
"""


class Solution(object):
    def maximalSquare(self, matrix):
        """
        :type matrix: List[List[str]]
        :rtype: int
        """
        # 处理边界情况：如果矩阵为空，返回0
        if not matrix or not matrix[0]:
            return 0

        # 获取矩阵的行数和列数
        rows, cols = len(matrix), len(matrix[0])

        # 创建dp数组，dp[i][j]表示以(i,j)为右下角的最大正方形的边长
        # 为了方便处理边界，我们创建一个比原矩阵多一行一列的dp数组
        dp = [[0] * (cols + 1) for _ in range(rows + 1)]

        # 记录最大正方形的边长
        max_side = 0

        # 遍历原矩阵的每个位置
        for i in range(1, rows + 1):
            for j in range(1, cols + 1):
                # 如果当前位置是'1'，才可能形成正方形
                if matrix[i - 1][j - 1] == '1':
                    # 状态转移方程：
                    # dp[i][j] = min(dp[i-1][j], dp[i][j-1], dp[i-1][j-1]) + 1
                    # 解释：以(i,j)为右下角的最大正方形边长，
                    # 取决于其上方、左方、左上方三个位置能形成的最大正方形边长的最小值加1
                    # 因为要形成正方形，必须保证这三个方向都能扩展
                    dp[i][j] = min(dp[i - 1][j], dp[i][j - 1], dp[i - 1][j - 1]) + 1

                    # 更新全局最大边长
                    max_side = max(max_side, dp[i][j])
                # 如果当前位置是'0'，dp[i][j]保持为0，因为无法形成包含'1'的正方形

        # 返回最大正方形的面积（边长的平方）
        return max_side * max_side

if __name__ == '__main__':
    matrix = [
        ["1", "0", "1", "0", "0"],
        ["1", "0", "1", "1", "1"],
        ["1", "1", "1", "1", "1"],
        ["1", "0", "0", "1", "0"]
    ]
    print(Solution().maximalSquare(matrix))